const API_BASE = "http://localhost:8000";
const APP_NAME = "shop_agent";

/**
 * 1. Create or initialize a persistent PostgreSQL session for a user
 */
export async function initChatSession(userId, sessionId) {
    const res = await fetch(
        `${API_BASE}/apps/${APP_NAME}/users/${userId}/sessions/${sessionId}`,
        {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                state: { active_user_id: userId },
            }),
        }
    );
    if (!res.ok && res.status !== 409) {
        throw new Error(`Failed to init session: ${res.status}`);
    }
    return res.json();
}

/**
 * 2. Send a message and receive the agent's final response + tool payloads
 */
export async function sendMessage(userId, sessionId, messageText) {
    const res = await fetch(`${API_BASE}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            app_name: APP_NAME,
            user_id: userId,
            session_id: sessionId,
            new_message: {
                role: "user",
                parts: [{ text: messageText }],
            },
        }),
    });

    if (!res.ok) {
        throw new Error(`Agent error: ${res.status}`);
    }

    const events = await res.json();

    // Extract structured tool results (for rendering product cards) and final text
    let recommendedProducts = [];
    let replyText = "";

    for (const ev of events) {
        const parts = ev?.content?.parts || [];
        for (const part of parts) {
            if (part.functionResponse?.name === "recommend_products") {
                recommendedProducts = part.functionResponse.response?.recommendations || [];
            }
            if (part.text) {
                replyText = part.text;
            }
        }
    }

    return { replyText, recommendedProducts };
}

/**
 * 3. Optional: Stream tokens & tool calls live via Server-Sent Events (/run_sse)
 */
export async function streamMessage(userId, sessionId, messageText, onEvent) {
    const res = await fetch(`${API_BASE}/run_sse`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            app_name: APP_NAME,
            user_id: userId,
            session_id: sessionId,
            streaming: true,
            new_message: {
                role: "user",
                parts: [{ text: messageText }],
            },
        }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n");
        buffer = lines.pop();

        for (const line of lines) {
            if (line.startsWith("data: ")) {
                const payload = JSON.parse(line.slice(6));
                onEvent(payload);
            }
        }
    }
}
