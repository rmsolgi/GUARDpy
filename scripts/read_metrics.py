import pickle
import utils
import os

if __name__=='__main__':
    root_path=utils.get_root_path()
    model_name='Bayesian_10k_cross_val'
    metrics_path=os.path.join(root_path,'lib', 'models', model_name,'metrics.pkl')
    test_metrics_path=os.path.join(root_path,'lib', 'models', model_name,'Testing_metrics.pkl')
    with open(metrics_path, 'rb') as file:
        metrics=pickle.load(file)
    with open(test_metrics_path, 'rb') as file:
        test_metrics=pickle.load(file)

    #print(metrics['eval'].keys())

    print('train_accuracy', metrics['train']['accuracy'])
    print('train_precision', metrics['train']['precision'])
    print('train_recall', metrics['train']['recall'])
    print('train_f1_score', metrics['train']['f1_score'])
    
    print('eval_accuracy', metrics['eval']['accuracy'])
    print('eval_precision', metrics['eval']['precision'])
    print('eval_recall', metrics['eval']['recall'])
    print('eval_f1_score', metrics['eval']['f1_score'])
    



    #print(test_metrics['Testing'].keys())
    print('test_accuracy', test_metrics['Testing']['accuracy'])
    print('test_precision', test_metrics['Testing']['precision'])
    print('test_recall', test_metrics['Testing']['recall'])
    print('teset_f1_score', test_metrics['Testing']['f1_score'])
 