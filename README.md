# SMS Spam Detection Using Machine Learning

## About

This project focuses on classifying SMS messages as **Spam** or **Ham (Not Spam)** using Machine Learning.

The goal was to explore how text data can be processed and used to train machine learning models for spam detection.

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
- Jupyter Notebook
- Joblib

## Workflow

The following steps were performed during the project:

1. **Data Cleaning:** Checked for missing values and removed duplicate messages.
2. **Exploratory Data Analysis:** Explored the distribution of spam and ham messages, message lengths, and common text patterns.
3. **Data Preparation:** Separated features and target labels and split the dataset into training and testing sets (80:20).
4. **Text Vectorization:** Used TF-IDF (Term Frequency-Inverse Document Frequency) to convert text messages into numerical features.
5. **Model Training:** Trained and evaluated three machine learning algorithms.
6. **Hyperparameter Tuning:** Used GridSearchCV to find suitable parameters for the Linear SVM model.
7. **Model Evaluation:** Compared models using accuracy, precision, recall, F1-score, and confusion matrices.
8. **Testing:** Tested the trained model with custom SMS messages.

## Models Implemented

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

## Model Performance

The tuned Linear SVM achieved the best overall performance among the evaluated models.

| Metric | Score |
|---|---:|
| Accuracy | 98.16% |
| Precision | 95.16% |
| Recall | 90.08% |
| F1-Score | 92.55% |

**Best Parameters:**
- `C = 1`
- `class_weight = balanced`

## Model Saving

The trained SVM pipeline was saved using Joblib so it can be loaded and reused without training the model again.

```python
import joblib

joblib.dump(best_svm_pipeline, "spam_detection_model.pkl")
```

## How to Run

1. Clone this repository:

```bash
git clone <your-repository-url>
```

2. Navigate to the project folder:

```bash
cd SMS-Spam-Detection
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

4. Open the Jupyter Notebook:

```bash
jupyter notebook
```

5. Run the notebook cells in order to explore the data, train the models, and evaluate their performance.

## Key Learnings

Through this work, I gained practical experience in:

- Cleaning and exploring real-world text data.
- Converting text into numerical features using TF-IDF.
- Training and comparing classification models.
- Understanding precision, recall, and F1-score.
- Performing hyperparameter tuning using GridSearchCV.
- Saving and reusing a trained machine learning pipeline.

## Conclusion

This was a useful hands-on learning experience that helped me understand the basic workflow of a text classification problem using Machine Learning. It also improved my understanding of model training, evaluation, and tuning.

**Note:** The reported results are based on the test dataset used in this experiment. Performance on new, real-world messages may vary.
