async function scanMessage() {
    const input = document.getElementById('messageInput').value;
    const btn = document.getElementById('scanBtn');

    if (!input.trim()) {
        alert("Please enter a message first.");
        return;
    }

    // UI Loading State
    btn.innerHTML = "Scanning...";
    btn.disabled = true;

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: input }),
        });

        const data = await response.json();

        displayResults(data);

    } catch (error) {
        console.error('Error:', error);
        alert("An error occurred while connecting to the server.");
    } finally {
        btn.innerHTML = "Scan Message";
        btn.disabled = false;
    }
}

function displayResults(data) {
    const section = document.getElementById('resultSection');
    const title = document.getElementById('resultTitle');
    const meter = document.getElementById('toxicityMeter');
    const confidenceVal = document.getElementById('confidenceValue');
    const triggerSection = document.getElementById('triggerSection');
    const triggerList = document.getElementById('triggerList');
    const safeMsg = document.getElementById('safeMessage');

    section.classList.remove('hidden');

    // Animate Progress Bar
    setTimeout(() => {
        meter.style.width = data.confidence + "%";
    }, 100);

    confidenceVal.innerText = data.confidence + "%";

    if (data.is_toxic) {
        // TOXIC STATE
        title.innerText = "⚠️ Harassment Detected";
        title.style.color = "var(--danger)";
        meter.style.backgroundColor = "var(--danger)";

        // Show Triggers
        if (data.triggers && data.triggers.length > 0) {
            triggerSection.classList.remove('hidden');
            triggerList.innerText = data.triggers.join(", ").toUpperCase();
        } else {
            triggerSection.classList.add('hidden');
        }

        safeMsg.classList.add('hidden');

    } else {
        // SAFE STATE
        title.innerText = "✅ Safe Space Verified";
        title.style.color = "#4CAF50"; // distinct green
        meter.style.backgroundColor = "var(--safe)";

        triggerSection.classList.add('hidden');
        safeMsg.classList.remove('hidden');
    }
}
