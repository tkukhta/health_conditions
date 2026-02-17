from rdkit import Chem
from mordred import Calculator, descriptors
import pandas as pd
import numpy as np

# Function to compute RDKit features
def get_rdkit_feat(smi):
    mol = Chem.MolFromSmiles(smi)
    
    # Obtaining ligand descriptors
    descriptor_values = {name: getattr(Descriptors, name)(mol) for name, _ in Descriptors.descList}
    
    # Obtaining structural features
    structural_features = {
        "NumAtoms": mol.GetNumAtoms(),
        "NumHeavyAtoms": mol.GetNumHeavyAtoms(),
        "NumBonds": mol.GetNumBonds(),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol),
        "NumRigidBonds": mol.GetNumBonds() - Descriptors.NumRotatableBonds(mol),
        "FractionCSP3": Descriptors.FractionCSP3(mol),
        "NumAromaticRings": Descriptors.NumAromaticRings(mol),
        "NumAliphaticRings": Descriptors.NumAliphaticRings(mol),
        "NumSaturatedRings": Descriptors.NumSaturatedRings(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "TPSA": Descriptors.TPSA(mol),
        "LabuteASA": Descriptors.LabuteASA(mol),
        "HallKierAlpha": Descriptors.HallKierAlpha(mol),
        "BalabanJ": Descriptors.BalabanJ(mol),
        "BertzCT": Descriptors.BertzCT(mol),
        "Diameter": rdmolops.GetDistanceMatrix(mol).max(),
        "Radius": rdmolops.GetDistanceMatrix(mol).max() / 2 if rdmolops.GetDistanceMatrix(mol).max() > 0 else 0,
        "GraphDensity": (2 * mol.GetNumBonds()) / (mol.GetNumAtoms() * (mol.GetNumAtoms() - 1)) if mol.GetNumAtoms() > 1 else 0,
        "Kappa1": rdMolDescriptors.CalcKappa1(mol),
        "Kappa2": rdMolDescriptors.CalcKappa2(mol),
        "Kappa3": rdMolDescriptors.CalcKappa3(mol),
    }
    
    # Obtaining substructure counts
    substructures = {
        "NumAmideBonds": "[C](=[O])[NH]",
        "NumPhenylGroups": "c1ccccc1",
        "NumCarboxylGroups": "C(=O)[OH]",
        "NumKetones": "[CX3]=[OX1]",
        "NumEthers": "[OD2]([#6])[#6]",
        "NumAlcohols": "[OX2H]",
        "NumAldehydes": "[CX3H1](=O)[#6]",
        "NumEsters": "[CX3](=O)[OX2H0][#6]",
        "NumAmines": "[NX3;H2,H1,H0;!$(NC=O)]",
        "NumSulfurAtoms": "[SX2]"
    }
    substructure_counts = {key: len(mol.GetSubstructMatches(Chem.MolFromSmarts(pattern))) for key, pattern in substructures.items()}
    
    # Returning all RDKit features
    return {**descriptor_values, **structural_features, **substructure_counts}

# Function for getting RDKit features for the entire dataset
def get_lig_feat(smis):
    
    # Getting RDKit features
    feat_rdkit = []
    for smi in smis:
        mol = Chem.MolFromSmiles(smi)
        rdkit_feats = get_rdkit_feat(smi)
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
        feats = np.hstack([np.array(list(rdkit_feats.values())), np.array(fp)])
        feat_rdkit.append(feats)

    # Getting Mordred features
    calc = Calculator(descriptors, ignore_3D=True)
    mols = [Chem.MolFromSmiles(smi) for smi in smis]
    feat_mordred = calc.pandas(mols).to_numpy()

    # Replacing NaN values with the mean of the column
    feat_rdkit = np.vstack(feat_rdkit)
    ligand_features = np.hstack(feat_rdkit_processed, feat_mordred)
    col_means = np.nanmean(ligand_features, axis=0)
    nan_indices = np.isnan(ligand_features)
    ligand_features_processed = ligand_features.copy()
    ligand_features_processed[nan_indices] = np.take(col_means, np.where(nan_indices)[1])
    
    return ligand_features_processed

# Extracting and saving ligand features
dataset = pd.read_csv('./dataset_balanced.csv')
lig_data = dataset.drop_duplicates(subset='CID')
cids = lig_data['CID'].to_list()
smis = lig_data['SMILES'].to_list()
lig_feat = get_lig_feat(smis)
np.savez('./ligand_features.npz', cid=cids, features=lig_emb)