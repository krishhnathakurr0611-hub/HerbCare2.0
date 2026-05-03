// ============================================================
// chatbot.js — AI Doctor Chatbot Shared Logic
// ============================================================

(function() {
    // Determine API base URL
    const CHAT_API = window.location.origin;
    let chatHistory = [];

    window.toggleChatbot = function() {
        const chatWindow = document.getElementById('chatbot-window');
        if (!chatWindow) return;
        
        if (chatWindow.classList.contains('hidden')) {
            chatWindow.classList.remove('hidden');
            const input = document.getElementById('chat-input');
            if (input) input.focus();
        } else {
            chatWindow.classList.add('hidden');
        }
    };

    window.handleChatKey = function(e) {
        if (e.key === 'Enter') {
            window.sendChatMessage();
        }
    };

    window.sendChatMessage = async function() {
        const input = document.getElementById('chat-input');
        if (!input) return;
        const msg = input.value.trim();
        if (!msg) return;

        input.value = '';
        
        appendChatMessage(msg, 'user');
        
        const loadingId = 'loading-' + Date.now();
        appendChatLoading(loadingId);
        
        try {
            const res = await fetch(`${CHAT_API}/api/chatbot/chat`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: msg, history: chatHistory })
            });
            
            document.getElementById(loadingId)?.remove();

            if (!res.ok) {
                appendChatMessage("I'm having trouble connecting to the medical database. Please try again.", 'ai');
                return;
            }

            const data = await res.json();
            
            chatHistory.push({ role: 'user', text: msg });
            chatHistory.push({ role: 'assistant', text: data.reply });
            
            appendChatMessage(data.reply, 'ai');

        } catch (err) {
            const loadingEl = document.getElementById(loadingId);
            if (loadingEl) loadingEl.remove();
            appendChatMessage("Network error. Please check your connection.", 'ai');
        }
    };

    function appendChatMessage(text, sender) {
        const container = document.getElementById('chatbot-messages');
        if (!container) return;
        
        const div = document.createElement('div');
        div.className = `chat-msg msg-${sender}`;
        
        const bubble = document.createElement('div');
        bubble.className = 'msg-bubble';
        
        // Simple Markdown formatter
        let formattedText = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        formattedText = formattedText.replace(/\n/g, '<br/>');

        bubble.innerHTML = formattedText;
        
        div.appendChild(bubble);
        container.appendChild(div);
        container.scrollTop = container.scrollHeight;
    }

    function appendChatLoading(id) {
        const container = document.getElementById('chatbot-messages');
        if (!container) return;
        
        const div = document.createElement('div');
        div.className = 'chat-msg msg-ai';
        div.id = id;
        
        const bubble = document.createElement('div');
        bubble.className = 'msg-bubble chat-loading';
        bubble.textContent = 'Typing...';
        
        div.appendChild(bubble);
        container.appendChild(div);
        container.scrollTop = container.scrollHeight;
    }
})();
