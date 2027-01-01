\#  Email Phishing Detection System Using Machine Learning



\## Overview

A machine learning-based cybersecurity application that identifies potentially malicious phishing emails and distinguishes them from legitimate emails.



The application uses TF-IDF text features, additional email security features and a Multinomial Naive Bayes classifier. An interactive Streamlit dashboard allows users to analyze email messages and view model performance.



\## Features

\- Phishing and Safe email classification.

\- TF-IDF text feature extraction.

\- Suspicious keyword detection.

\- URL and shortened URL analysis.

\- IP-based URL detection.

\- Prediction probability display.

\- Interactive Streamlit dashboard.

\- Confusion matrix and classification report.



\## Technologies Used

\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Streamlit

\- Matplotlib and Seaborn

\- SciPy

\- Joblib



\## Model Performance



| Metric | Score |

|---|---:|

| Accuracy | 92.41% |

| Safe F1-Score | 92.48% |

| Phishing F1-Score | 92.34% |

| Macro F1-Score | 92.41% |



\### Confusion Matrix Results



| Result | Emails |

|---|---:|

| Safe correctly classified | 7,664 |

| Safe classified as phishing | 183 |

| Phishing classified as safe | 1,063 |

| Phishing correctly classified | 7,506 |



\## Project Structure



```text

Email\_Phishing\_Detection/

├── dataset/

├── model/

│   ├── phishing\_model.pkl

│   ├── confusion\_matrix.png

│   └── metrics.json

├── app.py

├── feature\_extraction.py

├── train\_model.py

├── requirements.txt

├── README.md

└── .gitignore

```



\## Installation and Usage



\### 1. Clone the repository



```bash

git clone https://github.com/DhruShetty2006/Email-Phishing-Detection-System-Using-Machine-Learning.git

cd Email-Phishing-Detection-System-Using-Machine-Learning

```



\### 2. Install dependencies



```bash

py -m pip install -r requirements.txt

```



\### 3. Run the application



```bash

py -m streamlit run app.py

```



\### 4. Train the model (optional)



Place the dataset at `dataset/emails.csv` and run:



```bash

py train\_model.py

```



The dataset is not included in this repository and must be obtained separately.



\## Limitations

\- Predictions depend on the training dataset.

\- The application does not independently verify sender identity or live URL reputation.

\- A Safe prediction does not guarantee that an email is harmless.



\## Future Enhancements

\- Real-time email scanning.

\- URL reputation checking.

\- Sender address verification.

\- Email platform integration.

\- Advanced machine learning and deep learning models.



\## Author

\*\*Dhru Shetty\*\*



\*Developed for educational purposes as a Machine Learning and Cybersecurity project.\*

