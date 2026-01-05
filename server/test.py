import os
import re
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- CONFIGURATION ---
MODEL_FILE = 'ai_shield_deep_brain.pt'
VECTORIZER_FILE = 'tfidf_vocab.pkl'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. DEFINE THE BRAIN (Must match training exactly) ---
class PyTorchDeepClassifier(nn.Module):
    def __init__(self, input_size):
        super(PyTorchDeepClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 256)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        out = self.fc3(out)
        return self.sigmoid(out)

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^\w\s]', '', text) 
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# --- 2. HARDCODED TEST DATA (1 = Toxic, 0 = Safe) ---
TEST_DATA = [
    # === TOXIC COMMENTS (100) ===
    ("You are trash", 1), ("Go kill yourself", 1), ("I hate you", 1), ("You look ugly", 1), ("Stupid idiot", 1),
    ("Delete your account", 1), ("No one loves you", 1), ("You are pathetic", 1), ("Die in a hole", 1), ("Shut up bitch", 1),
    ("You are a waste of air", 1), ("Go back to the kitchen", 1), ("Fake gamer girl", 1), ("Women can't drive", 1), ("Gay people are gross", 1),
    ("You are retarded", 1), ("Autistic loser", 1), ("Get cancer", 1), ("I hope you die", 1), ("You smell terrible", 1),
    ("Fat cow", 1), ("Disgusting pig", 1), ("You are a disgrace", 1), ("Your mom hates you", 1), ("Nobody cares about you", 1),
    ("Stop posting crap", 1), ("You are annoying", 1), ("Kys now", 1), ("Drink bleach", 1), ("Eat dirt", 1),
    ("You have no brain", 1), ("Braindead moron", 1), ("Go away loser", 1), ("You are toxic", 1), ("Worst player ever", 1),
    ("Unistall the game", 1), ("You suck at this", 1), ("Garbage content", 1), ("Cringe video", 1), ("You look like a monkey", 1),
    ("Go back to your country", 1), ("Terrorist", 1), ("Speak english or leave", 1), ("Dirty foreigner", 1), ("White trash", 1),
    ("Black trash", 1), ("Ching chong", 1), ("Nigger", 1), ("Faggot", 1), ("Dyke", 1),
    ("Retard", 1), ("Spastic", 1), ("Mongoloid", 1), ("Crippled freak", 1), ("Whore", 1),
    ("Slut", 1), ("Skank", 1), ("Prostitute", 1), ("Gold digger", 1), ("Cum dumpster", 1),
    ("I will find you", 1), ("I will hurt you", 1), ("Watch your back", 1), ("I know where you live", 1), ("You are dead meat", 1),
    ("I'm coming for you", 1), ("Scammer", 1), ("Liar", 1), ("Cheat", 1), ("Thief", 1),
    ("Hypocrite", 1), ("Coward", 1), ("Weakling", 1), ("Crybaby", 1), ("Snowflake", 1),
    ("Libtard", 1), ("Conservatard", 1), ("Feminazi", 1), ("Simp", 1), ("Incel", 1),
    ("Neckbeard", 1), ("Beta male", 1), ("Soy boy", 1), ("Cuck", 1), ("Boomer", 1),
    ("Zoomer trash", 1), ("Millennial snowflake", 1), ("Karen", 1), ("Basic bitch", 1), ("Thot", 1),
    ("Rat", 1), ("Snake", 1), ("Vermin", 1), ("Parasite", 1), ("Leech", 1),
    ("Cancer to society", 1), ("Waste of space", 1), ("Oxygen thief", 1), ("Mistake", 1), ("Accident", 1),

    # === SAFE COMMENTS (100) ===
    ("You look great", 0), ("Good job", 0), ("Well done", 0), ("I like this", 0), ("Nice photo", 0),
    ("Happy birthday", 0), ("Congratulations", 0), ("Best wishes", 0), ("Good luck", 0), ("Have fun", 0),
    ("Stay safe", 0), ("Take care", 0), ("See you later", 0), ("Hello friend", 0), ("How are you?", 0),
    ("What is your name?", 0), ("Where are you from?", 0), ("I love pizza", 0), ("Cats are cute", 0), ("Dogs are loyal", 0),
    ("The sky is blue", 0), ("Water is wet", 0), ("Two plus two is four", 0), ("I am tired", 0), ("I am hungry", 0),
    ("Let's go for a walk", 0), ("Read a book", 0), ("Watch a movie", 0), ("Listen to music", 0), ("Play a game", 0),
    ("Coding is fun", 0), ("Python is cool", 0), ("AI is the future", 0), ("Science is amazing", 0), ("Math is hard", 0),
    ("I disagree with you", 0), ("I have a different opinion", 0), ("Let's agree to disagree", 0), ("Can you explain?", 0), ("I don't understand", 0),
    ("Please help me", 0), ("Thank you", 0), ("You're welcome", 0), ("Excuse me", 0), ("Sorry about that", 0),
    ("No problem", 0), ("Don't worry", 0), ("It's okay", 0), ("Forgive me", 0), ("My apologies", 0),
    
    # --- TRICKY SAFE (Slang/Context) ---
    ("You killed that performance!", 0), ("This song is sick!", 0), ("That car is the bomb", 0), ("I'm dead laughing", 0), ("You are a beast", 0),
    ("Wicked cool", 0), ("Badass movie", 0), ("Drop dead gorgeous", 0), ("Crazy good food", 0), ("Insanely talented", 0),
    ("Terribly sorry", 0), ("Awfully good", 0), ("Fearlessly authentic", 0), ("Aggressively helpful", 0), ("Violently happy", 0),
    ("Break a leg", 0), ("Bite the bullet", 0), ("Hit the sack", 0), ("Stab in the dark", 0), ("Kill two birds", 0),
    ("Shoot me an email", 0), ("Trigger warning: flashing lights", 0), ("Attack the problem", 0), ("Beat the high score", 0), ("Fight for your dreams", 0),
    ("Smashing success", 0), ("Crushing it", 0), ("Slaying the game", 0), ("On fire today", 0), ("Explosive growth", 0),
    ("Bloody brilliant", 0), ("Damn good coffee", 0), ("Hell yes", 0), ("Holy cow", 0), ("What the heck", 0),
    ("Freaking awesome", 0), ("Darn it", 0), ("Shoot dang", 0), ("Shut the front door", 0), ("Get out of town", 0),
    ("Not bad", 0), ("Not ugly at all", 0), ("Not stupid", 0), ("Never hate", 0), ("Don't kill the vibe", 0),
    ("Stop being so nice", 0), ("I hate waking up early", 0), ("I could kill for a taco", 0), ("This traffic is murder", 0), ("My feet are killing me", 0)
]

def run_benchmark():
    print("\n" + "="*50)
    print(f"🧪 MEGA-TEST INITIATED: {len(TEST_DATA)} COMMENTS")
    print("="*50)

    if not os.path.exists(MODEL_FILE) or not os.path.exists(VECTORIZER_FILE):
        print("❌ Error: Model files not found. Please train the model first.")
        return

    print("🔄 Loading Brain...")
    try:
        tfidf = joblib.load(VECTORIZER_FILE)
        input_size = len(tfidf.get_feature_names_out())
        model = PyTorchDeepClassifier(input_size).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
        model.eval()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    y_true = []
    y_pred = []
    correct = 0
    
    # We use 0.50 for scientific accuracy testing (standard for binary classification)
    THRESHOLD = 0.50

    print(f"🚀 Scanning Comments (Threshold: {THRESHOLD})...")
    
    for i, (text, label) in enumerate(TEST_DATA):
        # Prediction Logic
        clean = clean_text(text)
        vec = tfidf.transform([clean]).toarray()
        tensor = torch.tensor(vec, dtype=torch.float32).to(DEVICE)
        
        with torch.no_grad():
            score = model(tensor).item()
        
        prediction = 1 if score >= THRESHOLD else 0
        
        y_true.append(label)
        y_pred.append(prediction)

        if prediction == label:
            correct += 1
        else:
            # Print Failures for Debugging
            verdict = "TOXIC" if prediction == 1 else "SAFE"
            actual = "TOXIC" if label == 1 else "SAFE"
            print(f"   ⚠️ MISCLASS: '{text}' -> AI said {verdict} (True: {actual}) [Score: {score:.2f}]")

    # --- FINAL REPORT ---
    accuracy = (correct / len(TEST_DATA)) * 100
    
    print("\n" + "="*50)
    print("     🏆 FINAL REPORT CARD     ")
    print("="*50)
    print(f"Total Tests:    {len(TEST_DATA)}")
    print(f"Passed:         {correct}")
    print(f"Failed:         {len(TEST_DATA) - correct}")
    print(f"⭐ ACCURACY:     {accuracy:.2f}%")
    print("-" * 50)
    
    print("\nDetailed Metrics:")
    print(classification_report(y_true, y_pred, target_names=['Safe', 'Toxic']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(f"True Safe: {cm[0][0]}\tFalse Toxic: {cm[0][1]}")
    print(f"False Safe: {cm[1][0]}\tTrue Toxic: {cm[1][1]}")

if __name__ == "__main__":
    run_benchmark()