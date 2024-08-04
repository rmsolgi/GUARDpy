import numpy as np
import utils
import os
import pickle
if __name__=='__main__':
    root_path=utils.get_root_path()
    samples_path=os.path.join(root_path,'lib','samples.pkl')
    with open(samples_path, 'rb') as file:
        samples=pickle.load(file)
    mins=[]
    sample_length=[]
    for k in samples.keys():
        if len(samples[k])>50:
            mins.append(np.min(samples[k]))
            sample_length.append(len(samples[k]))
    mins_array=np.array(mins)

    print('min of mins', np.min(mins_array))
    print('max of mins', np.max(mins_array))
    print('ave of mins', np.average(mins_array))
    print('std of mins', np.std(mins_array))
    print(len(mins))

    sample_length_array=np.array(sample_length)
    print(np.mean(sample_length))
