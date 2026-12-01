Network Intrusion Detection System (NSL-KDD + Random Forest)

Classifies a network connection as Normal or Suspicious using a Random Forest trained on the NSL-KDD dataset.

Requirements
Python 3.9 or newer
Internet connection (the dataset downloads on the first run)

Setup:
pip install numpy pandas matplotlib seaborn scikit-learn joblib kagglehub

Run:
python Network_Intrusion_Detection_System.py

Output:
Printed accuracy, precision, recall and F1
Three plots (class distribution, confusion matrix, feature importance)
nids_rf.pkl in the folder where you ran the script

