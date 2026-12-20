from pathlib import Path
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

FEATURES = ['Applicant_Income', 'Coapplicant_Income', 'Credit_Score',
            'Existing_Loans', 'DTI_Ratio', 'Savings', 'Collateral_Value',
            'Loan_Amount', 'Loan_Term']

def train():
    data = pd.read_csv(Path(__file__).with_name('loan_approval_data.csv'))
    data = data.dropna(subset=['Loan_Approved'])
    x = data[FEATURES]
    y = data.Loan_Approved.eq('Yes').astype(int)
    a, b, train_y, test_y = train_test_split(
        x, y, stratify=y, test_size=0.2, random_state=42)
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    model.fit(a, train_y)
    pred = model.predict(b)
    metrics = {'Accuracy': accuracy_score(test_y, pred),
               'Precision': precision_score(test_y, pred),
               'Recall': recall_score(test_y, pred),
               'F1': f1_score(test_y, pred)}
    return model, a.median(), metrics

if __name__ == '__main__':
    print(train()[2])
