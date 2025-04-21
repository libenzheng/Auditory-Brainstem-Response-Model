#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
import os
import _pickle as pickle

from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

import scipy.signal

import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib as mpl
import seaborn as sns
import itertools 

# time
from datetime import datetime 
# parallel in pandas
from pandarallel import pandarallel
pandarallel.initialize(nb_workers = 6,use_memory_fs = False)


def generate_ABR(import_path = 'data/'):
    print('>> Synthesizing ABR')
    _dir_pckl = os.listdir(import_path)
    _sort_str = '.pckl'
    _dir_pckl = [x for x in _dir_pckl if x[-len(_sort_str):]==_sort_str]
    df_files = pd.DataFrame(_dir_pckl,columns=['filename'])
    df_files['cate_name'] = df_files['filename'].apply(lambda x:x.split('.')[0])
    df_files['seed'] = df_files['cate_name'].apply(lambda x:int(x.split('_')[-1]))
    df_files = df_files.sort_values('seed').reset_index(drop=True)
    _file = df_files['filename'].to_list()[0]
    _save_list = generate_ABR_from_spike_data(_file)
    _save_name = 'generated_ABR/'+_file
    os.makedirs('generated_ABR/',exist_ok=True) 
    with open(_save_name, 'wb') as fp:
        pickle.dump(_save_list, fp) # added a seed
    print('Saved data: '+_save_name)
    _save_list = 0



def generate_ABR_from_spike_data(_file,import_path = 'data/'):
    _load_file = import_path+'/'+_file
    print('> Loading:',_load_file)
    with open(_load_file, 'rb') as fp:
        _loaded_list = pickle.load(fp)
    dict_spike,_delay_set,_key_set,start_position_set_R,ITD_set,fs,seed,df_ITD = _loaded_list
    _loaded_list = 0 # remove variable 

    _population_list = list(dict_spike.keys())
    _key_set = _population_list

    #### import spike train
    _df_spike_set = []
    for _key in _key_set:
        _spike_set = list(dict_spike[_key].values())
        _firing_rate_matrix = []
        _df_spikes = pd.DataFrame([_spike_set]).T
        _df_spikes.columns = ['Spike']
        _df_spikes['Object'] = _key
        _df_spike_set.append(_df_spikes)

    _df_spike_set = pd.concat(_df_spike_set)
    _df_spike_set['Neuron'] = _df_spike_set.index
    _df_concat_spike = _df_spike_set.pivot_table(index ='Object',values = 'Spike',aggfunc=np.concatenate)
    _df_concat_spike = pd.DataFrame(_df_concat_spike.to_records())

    _df_trials = []
    for _i_row,_row in list(_df_concat_spike.iterrows()):
        _spike = _row['Spike']
        _object = _row['Object']
        print('>> Segment spike data:',_object)
        _df_time = df_ITD[['TrialStart','Start_R','End_R']].copy()
        _df_time['Object'] = _object
        _func_extract_spike  = lambda x:_spike[(_spike > (x['TrialStart']+x['Start_R'])/fs)&(_spike < (x['TrialStart']+x['End_R'])/fs)]
        _df_time['SpikeTrain'] = _df_time.apply(_func_extract_spike,axis = 1)
        _df_trials.append(_df_time)
    _df_trials = pd.concat(_df_trials) 

    print('> Combining spike over object')
    _df_trials['TrialNumber'] = _df_trials.index.copy()
    _df_trials = _df_trials.reset_index(drop=True)
    _df_trials['AlignedSpike'] = _df_trials.apply(lambda x:x['SpikeTrain']-x['TrialStart']/fs-x['Start_R']/fs,axis = 1 )

    print('> Generating spike PSTH')
    def get_spike_hist_and_PSTH(spike_train):
        _precision = 1e6 # in us
        _sigma = 5e-5 # in 10 us 
        _max_length = int(1e5)
        spike_train = np.array(spike_train)
        _spike_train = np.round(spike_train.astype(np.double)*_precision, decimals = 0).astype(int)
        _length = np.max([_max_length,_spike_train.max()+1])
        _sigma = _sigma*_precision
        _time = np.arange(0,_length,1)/_precision
        _spike_stack = np.zeros(len(_time))
        for _spike in _spike_train:
            _spike_stack[_spike]+=1
        _PSTH = gaussian_filter1d(_spike_stack,_sigma)*_precision
        return _time[:_max_length],_spike_stack[:_max_length],_PSTH[:_max_length]
    _spike_psth_series = _df_trials['AlignedSpike'].parallel_apply(get_spike_hist_and_PSTH) # parallel computing

    _df_psth = _df_trials[['Object','TrialNumber']].copy()
    _df_psth['time'] = _spike_psth_series.apply(lambda x:x[0])
    _df_psth['spike_stack'] = _spike_psth_series.apply(lambda x:x[1])
    _df_psth['PSTH'] = _spike_psth_series.apply(lambda x:x[2])
    _df_trials = 0


    ## Generate ABR from PSTH
    # geometric information 
    _lambda = [0,0,0] # [distance-to-lambda,lateral,depth]
    _bregma = [4.45,0,0] # recording site
    _occipital = [-5.5,0,0] # reference site

    _propagation_speed = 25 # m/s 
    _attenuate_coef = 1 # exp(-x/coef)+C 
    _attenuate_baseline = 0.01

    _dict_position = {}  # all in mm
    _dict_position['ANF'] = [0,3,-2] # assumed 
    _dict_position['SBC'] = [-2.975,3.25,-6] # all following from atalas 
    _dict_position['GBC'] = [-4.025,3.2,-6.3]
    _dict_position['MSO'] = [-3.325,1.3,-8.3]
    _dict_position['LSO'] = [-3.5,1.75,-7.8]
    _dict_position['MNTB'] = [-3.15,0.75,-8.5]
    _dict_position['LNTB'] = [-3.325,1.75,-8.3]
    _dict_position['IC'] = [-1.75,2,-3.5]
    _dict_position['DNLL'] = [-1.925,2.5,-5]

    _df_position = pd.DataFrame(_dict_position).T
    _df_position = _df_position.reset_index()
    _df_position = _df_position.rename(columns = {0:'x',1:'y',2:'z','index':'Nucleus'})

    _df_position_L = _df_position.copy()
    _df_position_L['Lateral'] = 'L'
    _df_position_L['Object'] = _df_position_L['Nucleus']+'_L'
    _df_position_L['y'] = - _df_position_L['y']
    _df_position_R = _df_position.copy()
    _df_position_R['Lateral'] = 'R'
    _df_position_R['Object'] = _df_position_R['Nucleus']+'_R'
    _df_position = pd.concat([_df_position_L,_df_position_R])

    _ref = _lambda
    _df_position['d_to_lambda'] = (_df_position['x']-_ref[0])**2 + (_df_position['y']-_ref[1])**2 + (_df_position['z']-_ref[2])**2
    _df_position['d_to_lambda'] = np.sqrt(_df_position['d_to_lambda'])

    _ref = _bregma
    _df_position['d_to_bregma'] = (_df_position['x']-_ref[0])**2 + (_df_position['y']-_ref[1])**2 + (_df_position['z']-_ref[2])**2
    _df_position['d_to_bregma'] = np.sqrt(_df_position['d_to_bregma'])

    _ref = _occipital
    _df_position['d_to_occipital'] = (_df_position['x']-_ref[0])**2 + (_df_position['y']-_ref[1])**2 + (_df_position['z']-_ref[2])**2
    _df_position['d_to_occipital'] = np.sqrt(_df_position['d_to_lambda'])


    def func_compute_tuned_psth(row):
        _signal = row['PSTH']
        _fs = 1e6
        _att_ratio = row['attenuation']
        _n_delay = int(row['delay']*_fs*1e-3)
        _tuned_signal = np.roll(_signal,_n_delay)
        _tuned_signal*=_att_ratio
        return _tuned_signal[:]

    def func_compute_mean_trimed_length(_df_col): # reject traces with insurficient length
        _mode_len = _df_col.apply(len).mode().values[0]
        _df_col_reduced = _df_col[_df_col.apply(len)==_mode_len].copy()
        return _df_col_reduced.to_numpy().mean(axis = 0)

    def bp_filter(_signal):
        sos = scipy.signal.butter(2, [100,3e3], 'bandpass', fs=fs, output='sos')
        filtered = scipy.signal.sosfilt(sos, _signal)
        return filtered

    _sig_list = []
    _sig_flt_list = []
    _df_sig_all = []
    for _i_trace in _df_psth.TrialNumber.unique():
        if np.mod(_i_trace,10)==0:
            print(_i_trace,'/',len(_df_psth.TrialNumber.unique()))
        _df_fp = _df_psth[_df_psth['TrialNumber']==_i_trace].copy()

        _df_fp['Nucleus'] = _df_fp['Object'].apply(lambda x:x.split('_')[0])
        _df_fp['Lateral'] = _df_fp['Object'].apply(lambda x:x.split('_')[1])

        _d = 'd_to_occipital'
        _df_sig = _df_position.copy()
        _df_sig['delay'] = _df_sig[_d]/_propagation_speed
        _df_sig['attenuation'] =np.exp(-_df_sig[_d]/_attenuate_coef) + _attenuate_baseline

        # adjust to half due to less number of neurons in real
        _df_sig.loc[_df_sig['Nucleus']=='GBC','attenuation']*=0.5
        _df_sig.loc[_df_sig['Nucleus']=='SBC','attenuation']*=0.5
        _df_sig.loc[_df_sig['Nucleus']=='MNTB','attenuation']*=1 # larger MNTB cell contribution May 2022
        _df_sig.loc[_df_sig['Nucleus']=='LNTB','attenuation']*=0.5

        _df_sig = _df_sig.merge(_df_fp[['Object','time','spike_stack','PSTH']],on='Object')
        _df_sig['AdjustedPSTH'] = _df_sig.apply(func_compute_tuned_psth,axis=1)

        _signal = _df_sig['AdjustedPSTH'].to_numpy().mean(axis = 0)
        _filtered_signal = bp_filter(_signal)
        _sig_list.append(_signal)
        _sig_flt_list.append(_filtered_signal)
        _df_sig = 0 

    _save_list = [_df_psth,_sig_list,_sig_flt_list]
    return _save_list



