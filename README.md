# 💼 Employee Salary Prediction using Machine Learning

## 📌 Project Overview

Employee Salary Prediction is a Supervised Machine Learning project that predicts an employee's salary based on various employee-related attributes.

The project uses Regression Algorithms to identify patterns between employee characteristics and salary values. It helps estimate salaries using features such as age, years of experience, education, job title, location, and company size.

## 🎯 Project Objectives

- Analyze employee salary data.
- Perform data cleaning and preprocessing.
- Explore salary patterns using Exploratory Data Analysis (EDA).
- Identify important features affecting salary.
- Build and evaluate Machine Learning regression models.
- Predict salary for new employee records.

## 📂 Dataset Description

The dataset contains **1,200 records and 7 columns**.

| Column | Description |
|---|---|
| Age | Employee age |
| Years_Experience | Years of work experience |
| Education | Education qualification |
| Job_Title | Employee job title |
| Location | Employee location |
| Company_Size | Company size category |
| Salary | Target variable to predict |

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## 🔄 Project Workflow

1. Data Loading
2. Initial Data Inspection
3. Data Cleaning
4. Exploratory Data Analysis (EDA)
5. Feature Selection
6. Data Preprocessing
7. Train-Test Split
8. Model Building
9. Model Evaluation
10. Salary Prediction

## 🧹 Data Cleaning

The following data cleaning operations were performed:

- Checked missing values.
- Checked and removed duplicate records.
- Converted Salary into numeric format.
- Removed invalid salary values.
- Removed records with missing or zero/negative salary values.

## 📊 Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset and identify salary patterns.

Visualizations include:

- Salary Distribution using Histogram.
- Experience vs Salary using Scatter Plot.
- Salary Distribution by Job Title using Box Plot.
- Descriptive Statistical Analysis.

## 🤖 Machine Learning Algorithms

The following Regression Algorithms were included in the project:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

## 📈 Model Evaluation

The model evaluation metrics used are:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error while giving more weight to larger errors.
- **R² Score:** Measures how well the model explains variations in salary.

### Recorded Model Result

| Algorithm | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Gradient Boosting | 73,405.93 | 93,294.26 | 0.9507 |

**Note:** These are the recorded results from the saved notebook output. The model comparison output currently contains one result row.

## 🔮 Sample Salary Prediction

A sample employee record was used to predict salary.

**Input Details:**
- Age: 27
- Experience: 4 Years
- Education: Bachelor's
- Job Title: Data Analyst
- Location: Hyderabad
- Company Size: Medium

**Predicted Salary:** 700,848 (dataset currency/unit not independently documented).

## 📁 Project Structure

```text
Employee-Salary-Prediction/
│
├── dataset/
│   └── employee_salary.csv
│
├── Data_Cleaning.ipynb
├── EDA.ipynb
├── ML_Model.ipynb
├── model_comparison_results.csv
├── Project_Documentation.docx
└── README.md
```

*Adjust the filenames and folders to match your actual GitHub repository.*

## ⚠️ Limitations

- Dataset source and collection period are not documented.
- Salary currency and payment period are not confirmed.
- Predictions depend on the quality and representativeness of the dataset.
- The model is intended for educational purposes and should not be used as the sole basis for real-world salary or hiring decisions.

## 🏁 Conclusion

This project demonstrates an end-to-end Machine Learning workflow, including data cleaning, EDA, preprocessing, regression model development, model evaluation, and salary prediction.

The recorded Gradient Boosting result achieved an R² score of 0.9507. Further validation and comparison of all regression models are recommended to improve the reliability of the project.

## 👩‍💻 Author

**Poojitha Jakkula**

Aspiring Data Scientist

Skills: Python | SQL | Pandas | NumPy | Machine Learning | Data Analysis

---

⭐ If you find this project useful, consider giving this repository a star!
