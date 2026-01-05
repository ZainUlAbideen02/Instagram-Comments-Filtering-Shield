console.log("🛡️ AI SHIELD: EMERGENCY FIX LOADED");

let stats = { scanned: 0, blocked: 0, typing: 0 };
let customList = [];

// 1. LOAD SAVED DATA
chrome.storage.local.get(['scannedCount', 'blockedCount', 'typingCount', 'customBlockList'], (data) => {
    stats.scanned = data.scannedCount || 0;
    stats.blocked = data.blockedCount || 0;
    stats.typing = data.typingCount || 0;
    customList = data.customBlockList || [];
    updateHealthBanner();
});

// 2. KEEP LIST UPDATED
chrome.storage.onChanged.addListener((changes, area) => {
    if (area === 'local' && changes.customBlockList) {
        customList = changes.customBlockList.newValue;
        processedComments.clear(); // Force re-scan
    }
});

function updateStats() {
    chrome.storage.local.set({
        scannedCount: stats.scanned,
        blockedCount: stats.blocked,
        typingCount: stats.typing
    });
    updateHealthBanner();
}

// 3. HEALTH BANNER
function createHealthBanner() {
    if (document.getElementById('ai-health-banner')) return;
    const banner = document.createElement('div');
    banner.id = 'ai-health-banner';
    banner.style.cssText = 'position:fixed; bottom:20px; right:20px; background:white; padding:15px; border-radius:12px; box-shadow:0 4px 15px rgba(0,0,0,0.2); z-index:9999; font-family:sans-serif; min-width:200px;';
    banner.innerHTML = '<div style="font-size:12px; color:#888; margin-bottom:5px;">PAGE HEALTH SCORE</div><div id="health-grade" style="font-size:24px; font-weight:bold; color:#10b981;">A+</div><div id="health-text" style="font-size:12px; color:#10b981;">100% Safe</div>';
    document.body.appendChild(banner);
}

function updateHealthBanner() {
    createHealthBanner();
    const gradeEl = document.getElementById('health-grade');
    const textEl = document.getElementById('health-text');
    if (stats.scanned === 0) return;

    const toxicPercent = (stats.blocked / stats.scanned) * 100;
    if (toxicPercent < 5) {
        gradeEl.innerText = "A+"; gradeEl.style.color = "#10b981"; textEl.innerText = "Clean Comment Section"; textEl.style.color = "#10b981";
    } else if (toxicPercent < 15) {
        gradeEl.innerText = "B"; gradeEl.style.color = "#f59e0b"; textEl.innerText = "Mild Toxicity Detected"; textEl.style.color = "#f59e0b";
    } else {
        gradeEl.innerText = "D-"; gradeEl.style.color = "#ef4444"; textEl.innerText = "⚠️ HIGHLY TOXIC POST"; textEl.style.color = "#ef4444";
    }
}

// 4. INPUT MONITOR (RED BOX)
document.addEventListener('input', function (e) {
    const target = e.target;
    if (target.getAttribute('contenteditable') === 'true' || target.tagName === 'TEXTAREA') {
        const text = (target.innerText || target.value).toLowerCase();

        // Check AI for Input
        if (text.length > 3) {
            fetch('http://127.0.0.1:5000/predict', {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: text })
            })
                .then(res => res.json())
                .then(data => {
                    if (data.is_toxic) {
                        target.style.backgroundColor = "#ffebee";
                        target.style.border = "2px solid red";
                        stats.typing++; updateStats();
                    } else {
                        target.style.backgroundColor = "white";
                        target.style.border = "none";
                    }
                })
                .catch(() => { });
        }
    }
});

// 5. SCANNER (The Blur Engine)
const processedComments = new Set();

function scanAndShield() {
    // Broad selector to find ALL comments
    let comments = document.querySelectorAll('div[dir="auto"], span, h3, p');

    comments.forEach(element => {
        let text = element.innerText.toLowerCase();

        // Filter out garbage (UI elements, tiny text)
        if (!text || text.length < 3 || processedComments.has(element)) return;
        if (text.includes("reply") || text.includes("view") || text.includes("likes")) return;
        if (element.closest('nav') || element.closest('header')) return; // Ignore Menus

        processedComments.add(element);
        stats.scanned++;

        // A. CHECK CUSTOM LIST
        for (let word of customList) {
            if (text.includes(word)) {
                applyBlur(element, "Custom List");
                updateStats();
                return;
            }
        }

        // B. CHECK AI
        fetch('http://127.0.0.1:5000/predict', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: element.innerText })
        })
            .then(res => res.json())
            .then(data => {
                if (data.is_toxic) {
                    applyBlur(element, "AI Detected");
                    updateStats();
                }
            })
            .catch(err => { });
    });
}

// 6. BLUR FUNCTION (Forced)
function applyBlur(element, reason) {
    stats.blocked++;

    // Force the style directly
    element.setAttribute("style", "filter: blur(8px) !important; background-color: rgba(255,0,0,0.1) !important; cursor: pointer; transition: all 0.3s;");
    element.title = "🚫 Blocked: " + reason + " (Click to Reveal)";

    // Simple Toggle
    element.onclick = (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (element.style.filter === "none") {
            element.style.filter = "blur(8px)";
            element.style.backgroundColor = "rgba(255,0,0,0.1)";
        } else {
            element.style.filter = "none";
            element.style.backgroundColor = "transparent";
        }
    };
}

setInterval(scanAndShield, 1000);