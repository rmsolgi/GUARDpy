
import pymc as pm
from sklearn.preprocessing import StandardScaler
import numpy as np
import os
import pickle
import arviz as az
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import utils
from guardpy.model.utils import Bayesian_inference
def Bayesian_train(x_train, y_train):

        with pm.Model() as logistic_model:
                # Standardize input data
                scaler = StandardScaler()
                x_train_scaled = scaler.fit_transform(x_train)

                # Priors for weights and bias
                w = pm.Normal('w', mu=0, sigma=0.5, shape=x_train_scaled.shape[1])
                b = pm.Normal('b', mu=0, sigma=0.5)

                # Linear combination
                linear_comb = pm.math.dot(x_train_scaled, w) + b

                # Likelihood
                p = pm.Deterministic('p', pm.math.sigmoid(linear_comb))
                y_obs = pm.Bernoulli('y_obs', p=p, observed=y_train)

                # Inference with increased target_accept and more tuning steps
                trace = pm.sample(2000, tune=2000, target_accept=0.95, return_inferencedata=True)
                
        return logistic_model, trace, scaler


    
# def Bayesian_inference(x,trace,scaler):
#         # Standardize input data
#         x_scaled = scaler.transform(x)

#         # Extract weight and bias samples
#         samples_w = trace.posterior['w'].values.reshape(-1, x.shape[1])
#         samples_b = trace.posterior['b'].values.reshape(-1)

#         # Linear combination
#         linear_comb = np.dot(x_scaled, samples_w.T) + samples_b

#         # Logistic function
#         pred = 1 / (1 + np.exp(-linear_comb))

#         # Average predictions
#         mean_pred = np.mean(pred, axis=1)

#         return (mean_pred > 0.5).astype(int), mean_pred


def metrics(model_dir,y_train,y_train_pred,y_test,y_test_pred,pred_train=None,pred_test=None):

        # confusion_plot_path=os.path.join(model_dir, 'confusion_plot.png')
        probabilities_plot_path=os.path.join(model_dir, 'probabilities_plot.png')
        roc_plot_path=os.path.join(model_dir, 'roc_plot.png')

        # train_accuracy = np.mean(y_train_pred == y_train)
        # test_accuracy = np.mean(y_test_pred == y_test)
        # print(f'Training Accuracy: {train_accuracy:.4f}')
        # print(f'Testing Accuracy: {test_accuracy:.4f}')
    
        train_cm = confusion_matrix(y_train, y_train_pred)
        test_cm = confusion_matrix(y_test, y_test_pred)

        def average_probabilities(y_true, y_pred, y_prob):
                avg_probs = np.zeros((2, 2))
                counts = np.zeros((2, 2))
                
                for true_label, pred_label, prob in zip(y_true, y_pred, y_prob):
                        counts[true_label, pred_label] += 1
                        avg_probs[true_label, pred_label] += prob
                
                avg_probs = np.divide(avg_probs, counts, out=np.zeros_like(avg_probs), where=counts!=0)
                return avg_probs

        fig = plt.figure(figsize=(6, 6))
        ConfusionMatrixDisplay(train_cm).plot()
        plt.title('Training Confusion Matrix')
        train_confusion_plot_path=os.path.join(model_dir, 'train_confusion_plot.png')
        plt.savefig(train_confusion_plot_path, dpi=350)
        plt.close(fig)

        fig = plt.figure(figsize=(6, 6))
        ConfusionMatrixDisplay(test_cm).plot()
        plt.title('Evaluating Confusion Matrix')
        test_confusion_plot_path=os.path.join(model_dir, 'eval_confusion_plot.png')
        plt.savefig(test_confusion_plot_path, dpi=350)
        plt.close(fig)

        # # Display confusion matrices
        # fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # ConfusionMatrixDisplay(train_cm).plot(ax=axes[0])
        # axes[0].set_title('Training Confusion Matrix')

        # ConfusionMatrixDisplay(test_cm).plot(ax=axes[1])
        # axes[1].set_title('Testing Confusion Matrix')

        # plt.savefig(confusion_plot_path, dpi=350)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        # Training Confusion Matrix with Average Probabilities
        if (pred_train is not None) and (pred_test is not None): 
                train_avg_probs = average_probabilities(y_train, y_train_pred, pred_train)
                test_avg_probs = average_probabilities(y_test, y_test_pred, pred_test)
                im = axes[0].imshow(train_avg_probs, interpolation='nearest', cmap=plt.cm.Blues)
                axes[0].set_xticks(np.arange(2))
                axes[0].set_yticks(np.arange(2))
                axes[0].set_xticklabels(['Predicted 0', 'Predicted 1'])
                axes[0].set_yticklabels(['Actual 0', 'Actual 1'])
                for i in range(2):
                        for j in range(2):
                                text = axes[0].text(j, i, f'{train_avg_probs[i, j]:.2f}', ha='center', va='center', color='black')
                axes[0].set_title('Average Probabilities (Train)')
                fig.colorbar(im, ax=axes[0])

                # Testing Confusion Matrix with Average Probabilities
                im = axes[1].imshow(test_avg_probs, interpolation='nearest', cmap=plt.cm.Blues)
                axes[1].set_xticks(np.arange(2))
                axes[1].set_yticks(np.arange(2))
                axes[1].set_xticklabels(['Predicted 0', 'Predicted 1'])
                axes[1].set_yticklabels(['Actual 0', 'Actual 1'])
                for i in range(2):
                        for j in range(2):
                                text = axes[1].text(j, i, f'{test_avg_probs[i, j]:.2f}', ha='center', va='center', color='black')
                axes[1].set_title('Average Probabilities (Eval)')
                fig.colorbar(im, ax=axes[1])

                plt.savefig(probabilities_plot_path, dpi=350)

                # ROC Curve and AUC
                fpr, tpr, _ = roc_curve(y_test, pred_test)
                roc_auc = auc(fpr, tpr)
                plt.figure()
                plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Receiver Operating Characteristic (ROC)')
                plt.legend(loc='lower right')
                plt.savefig(roc_plot_path,dpi=350)

        train_precision = precision_score(y_train, y_train_pred, average='binary')
        train_recall = recall_score(y_train, y_train_pred, average='binary')
        train_f1 = f1_score(y_train, y_train_pred, average='binary')
        train_accuracy = accuracy_score(y_train, y_train_pred)


        test_precision = precision_score(y_test, y_test_pred, average='binary')
        test_recall = recall_score(y_test, y_test_pred, average='binary')
        test_f1 = f1_score(y_test, y_test_pred, average='binary')
        test_accuracy = accuracy_score(y_test, y_test_pred)


        metrics_path=os.path.join(model_dir,'metrics.pkl')

        metrics = {
        'train': {
                'precision': train_precision,
                'recall': train_recall,
                'f1_score': train_f1,
                'accuracy': train_accuracy,
        },
        'eval': {
                'precision': test_precision,
                'recall': test_recall,
                'f1_score': test_f1,
                'accuracy': test_accuracy,
        }
        }
        with open(metrics_path, 'wb') as file:
                pickle.dump(metrics,file)


def Bayesian_builder(name, x_train, y_train, x_test, y_test):

        
        project_root = utils.get_root_path()

        lib_dir = os.path.join(project_root, "lib")
        os.makedirs(lib_dir, exist_ok=True)

        models_dir=os.path.join(lib_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        model_dir = os.path.join(models_dir, name)
        os.makedirs(model_dir, exist_ok=False)

        logistic_model, trace, scaler=Bayesian_train(x_train,y_train)


        trace_path=os.path.join(model_dir, 'trace.nc')
        scaler_path=os.path.join(model_dir, 'scaler.pkl')

        trace_plot_path=os.path.join(model_dir, 'trace_plot.png')


        az.to_netcdf(trace, trace_path)
        with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
        
        #az.plot_trace(trace)
        #plt.subplots_adjust(hspace=0.35) 
        #plt.savefig(trace_plot_path, dpi=350)

        y_train_pred, pred_train = Bayesian_inference(x_train, trace, scaler)
        y_test_pred, pred_test = Bayesian_inference(x_test, trace, scaler)

        metrics(model_dir,y_train,y_train_pred,y_test,y_test_pred,pred_train,pred_test)


def frequentist_builder(name,  x_train, y_train, x_test, y_test):
        
        project_root = utils.get_root_path()

        lib_dir = os.path.join(project_root, "lib")
        os.makedirs(lib_dir, exist_ok=True)

        models_dir=os.path.join(lib_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        model_dir = os.path.join(models_dir, name)
        os.makedirs(model_dir, exist_ok=False)


        freq_model = LogisticRegression()
        freq_model.fit(x_train, y_train)
        y_train_pred = freq_model.predict(x_train)
        y_test_pred = freq_model.predict(x_test)

        model_path=os.path.join(model_dir,'freq_model.pkl')
        with open(model_path, 'wb') as file:
                pickle.dump(freq_model,file)
        

        metrics(model_dir, y_train,y_train_pred,y_test,y_test_pred)
        # print(np.mean(freq_model.coef_[0]))
        # print(np.std(freq_model.coef_[0]))
        # print(freq_model.intercept_)