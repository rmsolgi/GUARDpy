
import utils
from logistic_regression import Bayesian_builder, frequentist_builder
import pickle
import matplotlib.pyplot as plt
from utils import kolmogorov_smirnov_test
import os


if __name__=='__main__':

    root_path=utils.get_root_path()
    dataset_name='synthetic_from_test'
    dataset_path=os.path.join(root_path,'dataset','labeled_dataset','mission_canyon_dataset', dataset_name)
    
    with open(dataset_path, 'rb') as file:
        dataset=pickle.load(file)
    x_train=dataset['x_train']
    y_train=dataset['y_train']
    x_eval=dataset['x_eval']
    y_eval=dataset['y_eval']
    # Bayesian_builder('Bayesian_10k_cross_val',x_train,y_train,x_eval,y_eval)
    # frequentist_builder('frequentist_10k_cross_val',x_train,y_train,x_eval,y_eval)
    # stats, p_values= kolmogorov_smirnov_test(x_eval,x_train)
    # print(stats)
    # print(p_values)
    # model_path=r"C:\Users\Ryan\Docs\GUARDpy\lib\models\test_freq\test_freq.pkl"
    # with open(model_path, 'rb') as file:
    #     freq_model=pickle.load(file)

    # print(freq_model.intercept_)



    

    
