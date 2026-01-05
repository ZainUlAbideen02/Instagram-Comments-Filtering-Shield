AI Shield: Proactive Client-Side Defense Against Cyberbullying
🎓 Project Team

Muhammad Waqas ur Rehman (241441) 


Muhammad Mehshan Zafar (241399) 


Syed Muhammad Rayan (241415) 


Muhammad Zain ul Abideen (241475) 

🚩 Problem Statement
Traditional social media moderation is reactive and centralized. Toxic comments are often posted and visible to users for hours or days before a central server flags and removes them. During this "exposure gap," psychological harm occurs. Furthermore, centralized moderation requires sending private user data to third-party clouds, raising privacy concerns.
+3


AI Shield solves this by shifting detection to the client-side (browser). It acts as a "Second Layer of Defense" that provides:


Immediacy: Scans and blocks toxicity locally in real-time (zero network latency).
+1


Privacy: Analyzes data on a localhost server without ever sending user comments to an external cloud.
+1

🛠️ Tools & Technologies Used
The system is built using a hybrid architecture combining a local Python backend and a Chrome Extension frontend.
+1

Backend (The Brain)

Python: Core logic.


Flask: Local web server to handle API requests from the browser.


PyTorch: Deep learning framework running a 3-layer Feed-Forward Neural Network (MLP).
+1


Scikit-learn (TF-IDF): Vectorizes raw text into 7,000 numerical features.
+1


Pandas & NumPy: Data handling and preprocessing.

Frontend (The Shield)

JavaScript (Chrome Manifest V3): DOM manipulation to find and blur comments.


HTML/CSS: User interface for the "Red Box" warnings and "Health Score" dashboard.

📊 Dataset Source
The model was trained and validated using the Jigsaw Unintended Bias in Toxicity Classification dataset.

Name: Jigsaw Unintended Bias in Toxicity Classification

Link: https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification


Description: A massive dataset comprising ~1.8 million public comments labeled for toxicity.


Preprocessing: We addressed the severe 92% class imbalance by creating a balanced training set (50,000 Safe and 50,000 Toxic samples) to ensure the model learned actual toxic patterns rather than just guessing "Safe".
+2

🚀 How to Run the Code
Step 1: Start the AI Server
Navigate to the server folder in your terminal.

Install the required dependencies:

Bash

pip install -r requirements.txt
Launch the local Flask API:

Bash

python app.py

(The server will start at http://127.0.0.1:5000).

Step 2: Load the Chrome Extension
Open Google Chrome and go to chrome://extensions/.

Toggle "Developer mode" (top right corner).

Click "Load unpacked".

Select the extension folder from this project directory.

Open Instagram—the shield is now active! 
+1

📸 Key Features Overview

Visual Censorship: Automatically applies a CSS blur to toxic comments with a "Click to Reveal" option.
+2


Red Box Warning: Detects if you are typing a toxic comment and warns you before you post.
+1


Page Health Score: Displays a live safety percentage for the current page.
+1


Custom Blocklist: Allows users to manually filter specific words (e.g., "spoilers", "politics")