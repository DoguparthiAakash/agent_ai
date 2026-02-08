async function checkStatus() {
    try {
        // Check both Chat and Training servers
        const [resChat, resTrain] = await Promise.all([
            fetch(`${CHAT_API}/api/grammar/quick`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: "test" })
            }).catch(() => null),
            fetch(`${TRAIN_API}/api/status`).catch(() => null)
        ]);

        const ind = document.getElementById('sys-status');
        if (resChat && resTrain) {
            ind.innerText = "Ready";
            ind.style.color = "#00ffcc";
        } else if (resChat) {
            ind.innerText = "Training Server Offline";
            ind.style.color = "orange";
        } else if (resTrain) {
            ind.innerText = "Chat Server Offline";
            ind.style.color = "orange";
        } else {
            ind.innerText = "Servers Offline";
            ind.style.color = "red";
        }

        if (resTrain) {
            updateJobs();
        }
    } catch (e) {
        const ind = document.getElementById('sys-status');
        ind.innerText = "Servers Offline";
        ind.style.color = "red";
    }
}
