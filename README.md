# SMS Spam Detection Using Machine Learning

## Live Application

**Try the application:** [SMS Spam Detection – Live Demo](https://spamdetection-6tjamulgtbjkt9zcvjx673.streamlit.app/)

This application classifies SMS messages as **Spam** or **Ham (Not Spam)** using a trained Machine Learning model.

## About the Project

This project focuses on building a machine learning system that identifies spam messages from SMS text.

The project includes data cleaning, exploratory data analysis, text preprocessing, feature extraction, model training, hyperparameter tuning, evaluation, and deployment using Streamlit.

## Dataset

- **Dataset:** SMS Spam Collection Dataset
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Original Records:** 5,572 SMS messages
- **Features:** `label`, `message`
- **Classes:** Spam and Ham
- **Records after removing duplicates:** 5,169

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TF-IDF
- Joblib
- Streamlit
- Jupyter Notebook

## Project Workflow

1. **Data Cleaning:** Checked for missing values and removed duplicate messages.
2. **Exploratory Data Analysis:** Examined class distribution, message lengths, and common text patterns.
3. **Data Preparation:** Separated features and target labels and performed an 80:20 train-test split.
4. **Text Vectorization:** Applied TF-IDF to convert text messages into numerical features.
5. **Model Training:** Trained and evaluated three classification algorithms.
6. **Hyperparameter Tuning:** Used GridSearchCV to tune the Linear SVM model.
7. **Model Evaluation:** Evaluated models using accuracy, precision, recall, F1-score, and confusion matrix.
8. **Model Saving:** Saved the tuned model pipeline using Joblib.
9. **Application Development:** Built an interactive web application using Streamlit.
10. **Deployment:** Deployed the application using Streamlit Community Cloud.

## Models Implemented

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

## Model Performance

The tuned Linear SVM achieved the best overall performance among the evaluated models.

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 98.16% |
| Precision | 95.16% |
| Recall    | 90.08% |
| F1-Score  | 92.55% |

**Best Hyperparameters:**

- `C = 1`
- `class_weight = balanced`

## Web Application

The application allows users to:

- Enter or paste an SMS message.
- Classify the message as Spam or Ham.
- View the prediction result through an interactive interface.

**Technologies:** Python, Streamlit, Scikit-learn, Joblib.

## Project Structure

```text
SpamDetection/
│
├── app.py
├── spam_detection_model.pkl
├── requirements.txt
├── README.md
├── SMSSpamCollection
├── spam_detection_modelling.ipynb
└── .gitignore
```

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/chinthakindivishnuvardhan-beep/SpamDetection.git
```

### 2. Navigate to the project folder

```bash
cd SpamDetection
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Model Saving

The trained SVM pipeline was saved using Joblib so it can be loaded and reused without training the model again.

```python
import joblib

joblib.dump(best_svm_pipeline, "spam_detection_model.pkl")
```

## Key Learnings

Through this project, I gained practical experience in:

- Cleaning and exploring real-world text data.
- Text preprocessing and TF-IDF feature extraction.
- Training and comparing machine learning classification models.
- Evaluating models using different performance metrics.
- Hyperparameter tuning using GridSearchCV.
- Building an interactive application using Streamlit.
- Deploying a machine learning application online.

## Conclusion

This project provided hands-on experience with the complete machine learning workflow, from data preprocessing and model development to building and deploying an interactive application.

It strengthened my understanding of text classification, model evaluation, and practical machine learning deployment.
