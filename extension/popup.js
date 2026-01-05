// --- 1. SETUP LIVE LISTENER (Runs immediately) ---
chrome.storage.onChanged.addListener((changes, area) => {
    if (area === 'local') {
        console.log("Storage changed!", changes); // Debug log

        // Update the numbers instantly
        if (changes.scannedCount) updateText('scanned', changes.scannedCount.newValue);
        if (changes.blockedCount) updateText('blocked', changes.blockedCount.newValue);
        if (changes.typingCount) updateText('typing', changes.typingCount.newValue);

        // Update the list if it changed
        if (changes.customBlockList) renderList(changes.customBlockList.newValue);
    }
});

// --- 2. SETUP UI WHEN POPUP OPENS ---
document.addEventListener('DOMContentLoaded', function () {
    console.log("✅ Popup UI Loaded");

    // Load initial data
    chrome.storage.local.get(['scannedCount', 'blockedCount', 'typingCount', 'customBlockList'], function (data) {
        updateText('scanned', data.scannedCount || 0);
        updateText('blocked', data.blockedCount || 0);
        updateText('typing', data.typingCount || 0);
        renderList(data.customBlockList || []);
    });

    // Setup Buttons
    const addBtn = document.getElementById('addBtn');
    const wordInput = document.getElementById('wordInput');

    if (addBtn) addBtn.addEventListener('click', addWord);

    if (wordInput) {
        wordInput.addEventListener('keypress', function (e) {
            if (e.key === 'Enter') addWord();
        });
    }
});

// --- 3. HELPER FUNCTIONS ---

function updateText(id, value) {
    const el = document.getElementById(id);
    if (el) el.innerText = value;
}

function addWord() {
    const input = document.getElementById('wordInput');
    const word = input.value.toLowerCase().trim();
    if (!word) return;

    chrome.storage.local.get(['customBlockList'], function (data) {
        let list = data.customBlockList || [];
        if (!list.includes(word)) {
            list.push(word);
            chrome.storage.local.set({ customBlockList: list }, () => {
                input.value = ''; // Clear input
            });
        }
    });
}

function removeWord(wordToRemove) {
    chrome.storage.local.get(['customBlockList'], function (data) {
        let list = data.customBlockList || [];
        list = list.filter(item => item !== wordToRemove);
        chrome.storage.local.set({ customBlockList: list });
    });
}

function renderList(list) {
    const container = document.getElementById('wordList');
    if (!container) return;

    container.innerHTML = '';

    if (!list || list.length === 0) {
        container.innerHTML = '<div class="empty-msg" style="color:#888; font-size:11px; margin-top:5px;">No active words.</div>';
        return;
    }

    list.forEach(word => {
        const tag = document.createElement('div');
        tag.className = 'tag';
        // Inline styles to guarantee it looks good
        tag.style.cssText = "display:inline-flex; align-items:center; background:#334155; padding:4px 8px; border-radius:12px; margin:2px; font-size:12px;";
        tag.innerHTML = `${word} <span class="remove" data-word="${word}" style="margin-left:6px; cursor:pointer; color:#ef4444; font-weight:bold;">×</span>`;
        container.appendChild(tag);

        tag.querySelector('.remove').addEventListener('click', function () {
            removeWord(this.getAttribute('data-word'));
        });
    });
}