import pandas as pd
import pickle
import numpy as np
import os
import random
from guardpy.model import utils as guard_utils

def augment_data(labeled_data, augmentation, moment):
    x_train=[]
    y_train=[]
    total=len(labeled_data)
    for i in range (0,augmentation):
        
        random_indx=random.randint(0,total-1)
        random_samples=np.random.choice(labeled_data[random_indx][1], size=50, replace=True)
        rand0=random.random()
        if rand0<0.5:
            random_numbers = np.random.uniform(0,np.std(random_samples), size=2)
            rand=random.random()
            if rand<0.5:
                random_numbers=-random_numbers
        
            combined_samples = np.concatenate((random_samples, random_numbers))
        else:
            combined_samples=random_samples

        inputs=guard_utils.moment_transformation(combined_samples,moment)
        x_train.append(inputs)
        y_train.append(labeled_data[random_indx][2])
    return x_train, y_train
    


# def moment_transformation(samples, moment):
#     # inputs=[]
#     # inputs.append(np.mean(samples))
#     # inputs.append(np.std(samples))
#     # for k in range(3,moment):
#     #     inputs.append(utils.moment(samples,k))
#     inputs=guard_utils.moment_transformation(samples,moment)
#     return inputs


def synthetic_dataset_maker(labeled_data_path, moment, augmentation, from_train=True):
    with open(labeled_data_path, 'rb') as f:
        labeled_data = pickle.load(f)
    if from_train:
        train='train'
        test='test'
    else:
        train='test'
        test='train'

    name='synthetic_from_'+train
    save_dir=os.path.dirname(labeled_data_path)
    save_path=os.path.join(save_dir,name)
    
    x_train, y_train=augment_data(labeled_data[train],augmentation , moment)

    x_eval=[]
    y_eval=[]
    for d in labeled_data[train]:
        samples = d[1]
        inputs=guard_utils.moment_transformation(samples,moment)
        x_eval.append(inputs)
        y_eval.append(d[2])  

    x_test=[]
    y_test=[]
    for d in labeled_data[test]:
        samples = d[1]
        inputs=guard_utils.moment_transformation(samples,moment)
        x_test.append(inputs)
        y_test.append(d[2])   


    x_train = np.array(x_train)
    y_train = np.array(y_train)
    x_test = np.array(x_test)
    y_test = np.array(y_test)
    x_eval=np.array(x_eval)
    y_eval=np.array(y_eval)

    dataset={}
    dataset['x_train']=x_train
    dataset['y_train']=y_train

    dataset['x_test']=x_test
    dataset['y_test']=y_test

    dataset['x_eval']=x_eval
    dataset['y_eval']=y_eval

    with open(save_path, 'wb') as file:
        pickle.dump(dataset,file)

    return dataset



# # ucomment if synthetic data need to be regenerated.
# if __name__=='__main__':

#     project_root=utils.get_root_path()
#     labeled_data=os.path.join(project_root,'dataset','labeled_dataset','mission_canyon_dataset','labeled_samples.pkl')
#     synthetic_dataset_maker(labeled_data,6,10000,True)
  