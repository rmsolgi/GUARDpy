import pandas as pd
import pickle
import numpy as np
import os
import utils

def dataset_maker_from_grountruth(gtruth_train_path,gtruth_test_path,sample_path, save_dir, threshold=6, minimum_sample_size=50):

    minimum_smaple_threshold=minimum_sample_size

    with open(sample_path, 'rb') as fi:
        samples=pickle.load(fi)

    sufficient_samples=[]
    segments=[]
    for r,k in enumerate(samples.keys()):
        if len(samples[k])>=minimum_smaple_threshold:
            sufficient_samples.append(k)
            segments.append([r,samples[k]])


    criteria='road_width_total_meters'
    observation_df = pd.read_excel(gtruth_train_path)
    min_observation_df = observation_df.groupby('id')[criteria].min().reset_index()
    min_observation_df['id'] = min_observation_df['id'].astype(int)
    min_observation_df['below_threshold'] = (min_observation_df[criteria] < threshold).astype(int)

    Road_IDs=min_observation_df['id'].tolist()

    tain_data=[]
    for r in Road_IDs:
        if str(r) in sufficient_samples:
            label=min_observation_df.loc[min_observation_df['id'] == r, 'below_threshold'].values[0]
            tain_data.append([r,samples[str(r)],label])

    observation_df_2 = pd.read_excel(gtruth_test_path)
    min_observation_df_2 = observation_df_2.groupby('id')[criteria].min().reset_index()
    min_observation_df_2['id'] = min_observation_df_2['id'].astype(int)
    min_observation_df_2['below_threshold'] = (min_observation_df_2[criteria] < threshold).astype(int)

    Road_IDs_2=min_observation_df_2['id'].tolist()

    test_data=[]
    for r in Road_IDs_2:
        if str(r) in sufficient_samples:
            label=min_observation_df_2.loc[min_observation_df_2['id'] == r, 'below_threshold'].values[0]
            test_data.append([r,samples[str(r)],label])
        
    labeled_samples_path=os.path.join(save_dir,'labeled_samples.pkl')
    dict={}
    dict['train']=tain_data
    dict['test']=test_data
    dict['segments']=segments
    with open(labeled_samples_path, 'wb') as f:
        pickle.dump(dict,f)

   


# uncomment if labeled samples need to be regenerated
# if __name__=='__main__':
#     project_root=utils.get_root_path()
#     gt_train_path=os.path.join(project_root,'dataset','groundtruth','mission_canyon','groundtruth_train.xlsx')
#     gt_test_path=os.path.join(project_root,'dataset','groundtruth','mission_canyon','groundtruth_test.xlsx')

#     lib_dir=os.path.join(project_root,'lib')
#     sample_path=os.path.join(lib_dir,'samples.pkl')
#     dataset_dir=os.path.join(project_root,'dataset')

#     labeled_samples_dir=os.path.join(dataset_dir,'labeled_dataset')
#     save_dir = os.path.join(labeled_samples_dir, 'mission_canyon_dataset')
#     os.makedirs(save_dir, exist_ok=False)
#     dataset_maker_from_grountruth(gt_train_path,gt_test_path,sample_path,save_dir)


