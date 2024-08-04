import pickle

import logistic_regression
import utils
import os
import arviz as az
from guardpy.model.utils import Bayesian_inference



def test_bayes_model(model_dir, x_test, y_test):
    scaler_path=os.path.join(model_dir,'scaler.pkl')
    with open(scaler_path, 'rb') as file:
        scaler = pickle.load(file)
    
    trace_path=os.path.join(model_dir,'trace.nc')
    trace = az.from_netcdf(trace_path)

    y_test_pred, pred_test = Bayesian_inference(x_test, trace, scaler)
    save_name='Testing'
    
    utils.save_confusion_matrix(model_dir, save_name, y_test, y_test_pred)
    utils.save_matrics(model_dir,save_name, y_test, y_test_pred)


def test_frequentist_model(model_dir,x_test,y_test):
    model_path=os.path.join(model_dir,'freq_model.pkl')
    with open(model_path, 'rb') as file:
        freq_model = pickle.load(file)
    y_test_pred = freq_model.predict(x_test)
    save_name='Testing'
    utils.save_confusion_matrix(model_dir, save_name, y_test, y_test_pred)
    utils.save_matrics(model_dir,save_name, y_test, y_test_pred)




if __name__=='__main__':
    model_name='frequentist_10k_cross_val'
  
    #model_name='frequentist_10k_cross_val'
    root_path=utils.get_root_path()
    model_path=os.path.join(root_path,'lib','models',model_name)

    dataset_name='synthetic_from_test'
    dataset_path=os.path.join(root_path,'dataset','labeled_dataset','mission_canyon_dataset', dataset_name)
    
    with open(dataset_path, 'rb') as file:
        dataset=pickle.load(file)

    x_test=dataset['x_test']
    y_test=dataset['y_test']
    #test_bayes_model(model_path,x_test,y_test)
    test_frequentist_model(model_path,x_test,y_test)

