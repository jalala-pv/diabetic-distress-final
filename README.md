# Diabetic Distress Detection System

This project is a machine learning-powered web application built with Django that assesses a patient's risk of diabetic distress based on their health parameters. It offers different prediction models including Random Forest, Logistic Regression, and XGBoost, with an integrated admin panel for monitoring usage, managing users, and responding to feedback.

## 🚀 Setup & Installation

### 1. Prerequisites
Ensure you have Python 3.10+ installed on your system.

### 2. Virtual Environment Setup (Recommended)
```bash
python -m venv venv
venv\Scripts\activate   # On Windows
# source venv/bin/activate  # On Mac/Linux
```

### 3. Install Dependencies
A `requirements.txt` file has been provided with all necessary packages.
```bash
pip install -r requirements.txt
```

### 4. Download Machine Learning Models & Datasets
The trained models and datasets are hosted externally due to size limits.
- **Model File**: [Download diabetes_rf_model1.pkl](https://drive.google.com/file/d/1pyyp7qMyVielTEAAQpmww3mqB4LBYw_Y/view?usp=drive_link)
  - *Place this file in the `myapp/` directory.*
- **Dataset File**: [Download randomforest_dataset.csv](https://drive.google.com/file/d/1bcsr87kJqCzWrAZR56EUL5o6xcDSt1a3/view?usp=sharing)
  - *Place this file in the `myapp/` directory.*

### 5. Database Migrations
Run the standard Django setup commands to initialize your SQLite database:
```bash
python manage.py makemigrations
python manage.py migrate
```

### 6. Run the Application
Start the Django development server:
```bash
python manage.py runserver
```
Visit `http://127.0.0.1:8000/myapp/login_get/` to access the application.

---

## 🔐 Admin Accounts

The following administrative accounts have been pre-configured in the `admin` group. You can use these to access the Admin Dashboard directly from the main login page (`/myapp/login_get/`).

| Role | Email / Username | Password |
|---|---|---|
| Admin | `admin@admin.com` | `admin123` |
| Master Admin | `master@admin.com` | `master123` |

Upon logging in with either of these credentials, you will be automatically redirected to the **Admin Dashboard** (`/myapp/admin_home/`).

---

## 📂 Unused Templates Note

During the UI overhaul and transition to the modern glassmorphism design, some older templates were deprecated but left in the repository. 

In the `templates/users/` directory, the following HTML files are **unused** by the active application routes (`views.py`) and can be safely ignored or deleted:
- `new_xgb_upload.html` *(The active, routed template is `new_xgbupload.html`)*
- `randomupload.html` *(The active, routed template is `new_randomupload.html`)*
