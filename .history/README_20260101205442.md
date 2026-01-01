# ❓ Quora Duplicate Question Detection

A **Machine Learning & NLP-based web application** that detects whether two questions asked on **Quora** are **duplicate or not**.  
This project demonstrates an end-to-end workflow including data preprocessing, feature engineering, model training, evaluation, and **deployment on Hugging Face Spaces**.

🚀 **Live Website:**  
👉 https://huggingface.co/spaces/AnukulChandra/Quora_duplicate_question_detection  

> ⏳ *Note: The application may take some time to load on the first run, as large model files are downloaded automatically in the background.*

---

## 📌 Project Overview

Online platforms like Quora often contain multiple questions that ask the **same thing in different ways**.  
Detecting duplicate questions helps reduce redundancy and improves search and recommendation systems.

This project uses **Natural Language Processing (NLP)** and **Machine Learning techniques** to determine whether two given questions are semantically similar (duplicate) or not.

---

## ✨ Key Features

- 🔍 Detects duplicate vs non-duplicate questions
- 🧠 NLP-based text similarity analysis
- 🧹 Advanced text preprocessing & cleaning
- 🔢 Feature engineering from question pairs
- 🤖 Trained machine learning classification model
- 🌐 Deployed as a live web app on Hugging Face Spaces

---

## 🗂️ Dataset Information

- **Dataset:** Quora Question Pairs Dataset
- **Data Type:** Paired text data
- **Target Classes:**
  - Duplicate questions
  - Non-duplicate questions

---

## ⚙️ Technologies Used

- **Programming Language:** Python 🐍
- **Libraries & Tools:**
  - NumPy
  - Pandas
  - Scikit-learn
  - NLTK
  - Regex (re)
- **ML Task:** Binary Text Classification
- **Deployment Platform:** Hugging Face Spaces 🤗

---

## 🔍 Data Preprocessing

The following preprocessing techniques were applied to both questions:

- 🔡 Lowercasing text
- ❌ Removing punctuation & special characters
- 🧹 Removing stopwords
- ✂️ Tokenization
- 📐 Text normalization

---

## 🔢 Feature Engineering

Several features were extracted to capture semantic similarity, including:

- Length-based features
- Common word count
- Token overlap ratios
- Text similarity indicators

---

## 🤖 Model Training

- Combined engineered features with text representations
- Trained a supervised machine learning classification model
- Optimized hyperparameters
- Evaluated performance on unseen test data

---

## 📈 Model Evaluation Metrics

The model was evaluated using:

- ✅ Accuracy
- 📊 Precision
- 📉 Recall
- 📏 F1-score

---

## 🌐 Deployment

The final trained model is deployed using **Hugging Face Spaces**, allowing users to:

- ✍️ Input two custom questions
- 🔮 Instantly check if they are duplicates
- ⚡ Get real-time predictions via a web interface

🔗 **Live Application:**  
https://huggingface.co/spaces/AnukulChandra/Quora_duplicate_question_detection

---

## 🧪 Example Usage

**Question 1:**  
> *How can I learn machine learning effectively?*

**Question 2:**  
> *What is the best way to learn machine learning?*

**Prediction:**  
> ✅ Duplicate Questions

---

## 📁 Project Structure

```
├── data/
│   └── quora_question_pairs.csv
├── notebooks/
│   └── quora_duplicate_detection.ipynb
├── model/
│   └── trained_model.pkl
├── app.py
├── requirements.txt
└── README.md
```

---

## 🚀 Future Improvements

- 🔄 Deep learning models (Siamese Networks, BERT)
- 🌍 Multilingual duplicate detection
- 📊 Semantic similarity visualization
- 🧠 Explainable AI techniques

---

## 👨‍💻 Author

**Anukul Chandra**  
🎓 BSc in Computer Science & Engineering  
🤖 Machine Learning & AI Enthusiast  

🔗 Hugging Face Profile: https://huggingface.co/AnukulChandra  

---

## ⭐ Acknowledgements

- Quora for the dataset
- Hugging Face for deployment support
- Open-source NLP community

---

⭐ *If you find this project useful, feel free to star the repository!*  
