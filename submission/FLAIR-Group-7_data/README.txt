FLAIR-Group-7 -- Dataset for "Heterogeneous Federated Committees for Credit Card Fraud Detection"
=====================================================================================================

SOURCE
  Credit Card Fraud Detection dataset, Machine Learning Group, Universite Libre de Bruxelles (ULB).
  Dal Pozzolo, A.; Caelen, O.; Johnson, R. A.; and Bontempi, G. 2015. Calibrating probability with
  undersampling for unbalanced classification. IEEE Symposium Series on Computational Intelligence.
  Download: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud  (file creditcard.csv)
  Accessed: 6 September 2026.
  We did not collect, scrape or modify any data; the public file is used as downloaded.

FILE AND VERSION CHECK
  creditcard.csv is 150,828,752 bytes (about 151 MB), too large to include in this zip.
  Run download_data.py (or download it from the link above) and place it at:
      <project folder>/data/raw/creditcard.csv
  Its SHA-256 must be:
      76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89
  download_data.py and the notebook both check this value and stop if the file differs.

SIZE
  284,807 transactions (rows) from two days in September 2013 (European cardholders).
  492 fraudulent transactions (0.172%); 284,315 legitimate.
  31 columns. 1,081 rows are exact duplicates of another row; all rows are kept.

FEATURES (30)
  Time    seconds elapsed since the first transaction in the dataset
  V1-V28  numeric principal components (PCA) produced by the dataset's creators to anonymize
          the original card features (the original features are not available)
  Amount  transaction amount

TARGET VARIABLE
  Class   1 = fraud, 0 = legitimate

PREPROCESSING BEFORE THE DATA REACHES THE NOTEBOOK
  None. The notebook reads the raw CSV. All preprocessing happens inside the notebook (and the
  heterofl code it calls):
    1. Stratified splits with split seed 42: 20% test set; 15% of the rest as validation set;
       10% of the remaining rows as the unlabeled proxy set; the rest is the bank pool
       (test 56,962 rows / 98 fraud; validation 34,177 / 59; proxy 19,367 / 34;
       bank pool 174,301 / 301).
    2. Amount is log-transformed: log(1 + Amount).
    3. All 30 features are standardized with a scaler fitted on the proxy set's features only.
    4. The bank pool is divided among three simulated banks (IID, or Dirichlet alpha = 1.0, 0.5,
       0.1), with at least 10 fraud cases and 1,000 legitimate rows per bank.

CONTENTS OF THIS ZIP
  README.txt        this file
  download_data.py  downloads creditcard.csv from Kaggle and verifies its SHA-256
