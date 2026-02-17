#############################################################################################################################################
### SETUP
#############################################################################################################################################

# Importing libraries
import os
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score

#############################################################################################################################################

#############################################################################################################################################
### LOADING DATASET
#############################################################################################################################################

# Loading protein:ligand associations
dataset = pd.read_csv('./dataset_balanced.csv')
dataset = dataset[dataset['RID'] != 177]
dataset = dataset[dataset['RID'] != 208]
dataset = dataset[dataset['RID'] != 222]
association_rids = dataset['RID'].to_list()
association_cids = dataset['CID'].to_list()
y = dataset['ACTIVITY'].to_list()

# Loading protein features
rec_feat_lib = np.load('./protein_features.npz')
rids = rec_feat_lib['rid']
rec_feat = rec_feat_lib['features']

# Loading ligand features
lig_feat_lib = np.load('./ligand_features.npz')
cids = lig_feat_lib['cid']
lig_feat = lig_feat_lib['features']

# Mapping protein and ligand features to each association pair
rec_feat_dict = {rid: feat for rid, feat in zip(rids, rec_feat)}
X_rec_feat = np.array([rec_feat_dict[rid] for rid in association_rids])
lig_feat_dict = {cid: feat for cid, feat in zip(cids, lig_feat)}
X_lig_feat = np.array([lig_feat_dict[cid] for cid in association_cids])

# Normalizing Ligand features
X_lig_feat = np.nan_to_num(X_lig_feat, nan=0.0, posinf=1e6, neginf=-1e6)
scaler = StandardScaler()
scaler.fit(X_lig_feat)
X_lig_feat = scaler.transform(X_lig_feat)
joblib.dump(scaler, './ligand_features_scaler.pkl')

# Combining all features
X = np.hstack((X_rec_feat, X_lig_feat))

#############################################################################################################################################

#############################################################################################################################################
### TRAINING AND EVALUATING PROTEIN:LIGAND CLASSIFIER
#############################################################################################################################################

# Splitting large GPCR:ligand dataset in half for transfer learning
X_train, X_test, y_train, y_test, rid_train, rid_test = train_test_split(X, y, association_rids, test_size=0.1, random_state=42)

# Create DMatrix (required for GPU training)
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# Set parameters
params = {
    'objective': 'binary:logistic',
    'eval_metric': 'aucpr',
    'max_depth': 10,
}

# Train the model
classifier = xgb.train(params, dtrain, num_boost_round=1000)

# Evaluate (optional)
y_hat = classifier.predict(dtest)

classifier.save_model(f'./classifier.bin')
np.savez('./y_values.npz', rid=rid_test, y=y_test, y_hat=y_hat)

#############################################################################################################################################

