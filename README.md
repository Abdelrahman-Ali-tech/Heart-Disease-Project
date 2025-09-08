# ❤️ Heart Disease Predictor

A **Machine Learning web application** built with **Streamlit** to predict the risk of heart disease based on user health data.  
The model is trained on the **UCI Heart Disease Dataset**, with feature preprocessing and hyperparameter optimization.

---

## 📌 Features
- Interactive **Streamlit interface**.
- Input personal and health-related data (age, blood pressure, cholesterol, heart rate, etc.).
- Predict the **likelihood of heart disease** (Healthy / Heart Disease).
- Display **prediction probabilities** with visual charts.
- Machine Learning pipeline with preprocessing + model stored as `.pkl` files for reproducibility.
- Trained model achieves optimized performance via **GridSearchCV**.

---

## 📂 Project Structure
```

Heart\_Disease\_Project/
│── data/
│   └── heart\_disease.csv
│
│── notebooks/
│   ├── 01\_data\_preprocessing.ipynb
│   ├── 02\_pca\_analysis.ipynb
│   ├── 03\_feature\_selection.ipynb
│   ├── 04\_supervised\_learning.ipynb
│   ├── 05\_unsupervised\_learning.ipynb
│   └── 06\_hyperparameter\_tuning.ipynb
│
│── models/
│   └── final\_model.pkl
│
│── ui/
│   └── app.py   # Streamlit UI
│
│── deployment/
│   └── ngrok\_setup.txt
│
│── results/
│   └── evaluation\_metrics.txt
│
│── README.md
│── requirements.txt
│── .gitignore

````

---

## ⚙️ Installation & Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Heart_Disease_Project.git
   cd Heart_Disease_Project
````

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:

   ```bash
   streamlit run ui/app.py
   ```

---

## 📊 Machine Learning Workflow

1. **Data Preprocessing**

   * Handle missing values
   * Encode categorical features
   * Scale numerical values

2. **Feature Engineering**

   * PCA for dimensionality reduction
   * Feature importance ranking (Random Forest, Chi-Square, RFE)

3. **Supervised Learning**

   * Logistic Regression
   * Decision Tree
   * Random Forest
   * Support Vector Machine (SVM)

4. **Unsupervised Learning**

   * K-Means Clustering
   * Hierarchical Clustering

5. **Model Optimization**

   * Hyperparameter tuning using **GridSearchCV** & **RandomizedSearchCV**

6. **Deployment**

   * Streamlit app for user interaction
   * Optional: Deploy via **Ngrok** for public access

---

## 🚀 Usage

* Open the app using:

  ```bash
  streamlit run ui/app.py
  ```
* Enter your health information in the sidebar.
* The model will display:

  * Prediction outcome (**Healthy** / **Heart Disease**)
  * Probability of each class
  * Visual chart of prediction confidence

---

## 📈 Results

* Classification reports, confusion matrices, and feature importances are saved in:

  ```
  results/evaluation_metrics.txt
  ```
* Final optimized model is saved in:

  ```
  models/final_model.pkl
  ```

---

## 📦 Requirements

Main libraries used:

* **Python 3.11+**
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* Streamlit
* Altair
* Joblib

Install all with:

```bash
pip install -r requirements.txt
```

---

## 📑 Dataset

* **Heart Disease UCI Dataset**
  [UCI Repository Link](https://archive.ics.uci.edu/ml/datasets/heart+disease)

---

## 🤝 Contribution

Contributions are welcome!

1. Fork the repo
2. Create a new branch (`git checkout -b feature-name`)
3. Commit changes (`git commit -m "Add feature"`)
4. Push to branch (`git push origin feature-name`)
5. Create a Pull Request

---

## 📝 License

This project is for **educational purposes**.
Feel free to use and modify for learning and research.


