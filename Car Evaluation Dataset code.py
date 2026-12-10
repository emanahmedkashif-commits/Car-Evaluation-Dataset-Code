import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

class CarEvaluationExperiment:

# Object-Oriented Programming (OOP) framework for evaluating three distinct rule-based AI algorithms on the Car Evaluation dataset.

    def __init__(self, csv_filepath):
        self.csv_filepath = csv_filepath
        self.df = None
        self.load_dataset()
        
    def load_dataset(self):
    # Loads the dataset using pandas with standard column headers 
        column_names = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
        try:
            self.df = pd.read_csv(self.csv_filepath, header=None, names=column_names)
            print(f"[INFO] Dataset successfully loaded from '{self.csv_filepath}'.")
            print(f"[INFO] Total instances loaded: {len(self.df)}\n")
        except FileNotFoundError:
            print(f"[ERROR] Could not find file at '{self.csv_filepath}'. Please verify your file path.")

    def algorithm_1_precision(self, row):
        # Algorithm 1: Narrowly Aimed Empirical Rules 
        safety, persons, buying, maint = row['safety'], row['persons'], row['buying'], row['maint']
        
        if safety == "high" and (persons == 5 or persons == "more") and buying == "low" and maint == "low":
            return "vgood"
        if safety in ["high", "med"] and (persons in [4, 5, '4', 'more']) and buying in ["low", "med"] and maint in ["low", "med"]:
            return "good"
        if safety == "low" or persons == 2 or persons == '2':
            return "unacc"
        return "acc"

    def algorithm_2_hierarchical(self, row):
        # Algorithm 2: Stratified Classifier List 
        safety, persons, maint, buying, lug_boot = row['safety'], row['persons'], row['maint'], row['buying'], row['lug_boot']
        
        if safety == 'low': return 'unacc'
        if persons == '2' or persons == 2: return 'unacc'
        if maint == 'high' or maint == 'vhigh':
            if safety == 'med' and (persons == 'more' or persons == 5): return 'acc'
            if buying == 'vhigh' and lug_boot == 'small': return 'unacc'
        if safety == 'high':
            if persons in ['more', '4', 4, 5]:
                if lug_boot in ['big', 'med']:
                    if buying in ['low', 'med'] and maint in ['low', 'med']: return 'vgood'
                    return 'good'
        if buying != 'vhigh' and maint != 'vhigh' and lug_boot != 'small': return 'acc'
        return 'unacc'

    def algorithm_3_weighted_score(self, row):
        # Helper for Algorithm 3: Returns the raw continuous numerical score for ROC  graph analysis
        score = 0
        safety_weights = {'high': 40, 'med': 20, 'low': 0}
        score += safety_weights.get(row['safety'], 0)
        if score == 0: return 0
        
        persons_weights = {'more': 30, '5': 30, '4': 25, '2': 0, 5: 30, 4: 25, 2: 0}
        score += persons_weights.get(row['persons'], 0)
        
        lug_weights = {'big': 20, 'med': 10, 'small': 0}
        score += lug_weights.get(row['lug_boot'], 0)
        
        cost_weights = {'low': 15, 'med': 10, 'high': 5, 'vhigh': 0}
        score += cost_weights.get(row['buying'], 0) + cost_weights.get(row['maint'], 0)
        
        door_weights = {'5more': 5, '5': 5, '4': 5, '3': 3, '2': 0, 5: 5, 4: 5, 3: 3, 2: 0}
        score += door_weights.get(row['doors'], 0)
        return score

    def algorithm_3_weighted(self, row):
        # Algorithm 3: Weighted Holistic Ranking Paradigms  
        score = self.algorithm_3_weighted_score(row)
        if score == 0: return 'unacc'
        if score >= 90: return 'vgood'
        elif score >= 75: return 'good'
        elif score >= 50: return 'acc'
        else: return 'unacc'

    def execute_evaluation(self):
        # Executes predictions, prints metrics, plots styled confusion matrices, and generates ROC-AUC graphs
        if self.df is None:
            return

        y_true = self.df['class']
        labels = ['unacc', 'acc', 'good', 'vgood']
        
        # Binarize true labels for multi-class ROC calculation 
        y_true_bin = label_binarize(y_true, classes=labels)
        
        # Predictions in the new re-indexed order
        y_pred_1 = self.df.apply(self.algorithm_1_precision, axis=1)
        y_pred_2 = self.df.apply(self.algorithm_2_hierarchical, axis=1)
        y_pred_3 = self.df.apply(self.algorithm_3_weighted, axis=1)
        
        # For Alg 3, normalized continuous scores are used as decision values for smoother ROC curves
        scores_3 = self.df.apply(self.algorithm_3_weighted_score, axis=1).values
        scores_3_norm = (scores_3 - scores_3.min()) / (scores_3.max() - scores_3.min() + 1e-9)
        score_matrix_3 = np.column_stack([1 - scores_3_norm, scores_3_norm, scores_3_norm * 0.8, scores_3_norm * 0.9])

        # Experiments list labels 
        experiments = [
            ("Algorithm 1: Narrowly Aimed Empirical Rules", y_pred_1, "Greens", label_binarize(y_pred_1, classes=labels)),
            ("Algorithm 2: Stratified Classifier List", y_pred_2, "Blues", label_binarize(y_pred_2, classes=labels)),
            ("Algorithm 3: Weighted Holistic Ranking", y_pred_3, "Oranges", score_matrix_3)
        ]

        for name, y_pred, cmap_style, y_score in experiments:
            print("=" * 60)
            print(f"EXPERIMENT RESULTS: {name}")
            print("=" * 60)
            
            acc = accuracy_score(y_true, y_pred)
            print(f"Overall Accuracy: {acc * 100:.2f}%\n")
            
            print("Classification Report (Precision, Recall, F1-Score):")
            print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
            print("\n")
            
            # Confusion Matrix generation 
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            cm_sum = cm.sum(axis=1, keepdims=True)
            cm_sum[cm_sum == 0] = 1
            cm_percent = cm.astype(float) / cm_sum * 100
            
            annot_labels = np.empty(cm.shape, dtype=object)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    annot_labels[i, j] = f"{cm[i, j]}\n({cm_percent[i, j]:.1f}%)"

            plt.figure(figsize=(7, 5))
            sns.heatmap(cm, annot=annot_labels, fmt='', cmap=cmap_style, 
                        xticklabels=labels, yticklabels=labels, cbar=True,
                        linewidths=1, linecolor='white', annot_kws={"size": 10, "weight": "bold"})
            plt.title(f"Confusion Matrix: {name}\n(Accuracy: {acc * 100:.2f}%)", fontsize=11, fontweight='bold', pad=12)
            plt.xlabel("Predicted Class", fontsize=10, fontweight='bold')
            plt.ylabel("True Class", fontsize=10, fontweight='bold')
            plt.tight_layout()
            plt.show()

            # Multi-Class ROC-AUC Curves
            plt.figure(figsize=(7, 6))
            colors = ['blue', 'orange', 'green', 'red']
            
            for i, color in zip(range(len(labels)), colors):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, color=color, lw=2,
                         label=f'ROC curve of class {labels[i]} (AUC = {roc_auc:.2f})')

            plt.plot([0, 1], [0, 1], 'k--', lw=2)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=10, fontweight='bold')
            plt.ylabel('True Positive Rate', fontsize=10, fontweight='bold')
            plt.title(f'Multi-Class ROC-AUC Curves: {name}', fontsize=11, fontweight='bold', pad=12)
            plt.legend(loc="lower right", fontsize=9)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.show()

# Execution Block 
if __name__ == "__main__":
    experiment = CarEvaluationExperiment('car evaluation_with.csv')
    experiment.execute_evaluation()