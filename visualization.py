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
from scipy.signal import savgol_filter
def smooth_filter(_data):
    try:
        _data_smoothed = savgol_filter(_data,415,2)
    except:
        _data_smoothed = savgol_filter(_data,415,2)

    return _data_smoothed

def detrend_filter(_data):
    _data_trend = _data.copy()
    try:
        _data_trend = savgol_filter(_data_trend,5001,2)
    except:
        _data_trend = savgol_filter(_data_trend,5001,2)
    _data_detrend = _data - _data_trend
    return _data_detrend


def plot_ABR_trace(import_path = 'generated_ABR/'):
    
    print('>> Loading data: ',import_path)

    _dir_pckl = os.listdir(import_path)
    _sort_str = '.pckl'
    _dir_pckl = [x for x in _dir_pckl if x[-len(_sort_str):]==_sort_str]
    df_files = pd.DataFrame(_dir_pckl,columns=['filename'])
    df_files['import_name'] = import_path + df_files['filename']
    
    _filename = df_files['import_name'][0]
    print('> Import file: ',_filename)
    with open(_filename, 'rb') as fp:
        _loaded_list = pickle.load(fp)
    _df_psth,_sig_list,_sig_flt_list = _loaded_list
    
    print('> Plotting ABR trace')
    fig,ax = plt.subplots(figsize = [4,2],dpi = 300)
    _sig = np.array(_sig_list).mean(axis=0)
    _time = np.arange(0,1,1/1e5)
    _time -= 0.5
    _time*=100
    _sig = smooth_filter(_sig)
    _sig /= 1.5e3
    ax.plot(_time,_sig,c='k',lw = 1,label = 'raw')

    _sig = np.array(_sig_flt_list).mean(axis=0)
    _time = np.arange(0,1,1/1e5)
    _time -= 0.5
    _time*=100
    _sig = smooth_filter(_sig)
    _sig /= 1.5e3
    ax.plot(_time,_sig,c='dodgerblue',lw = 1,label = 'filtered')

    ax.legend(fontsize = 'small',framealpha = 0)
    ax.set_xlim([0,8])
    ax.set_xticks([0,2,4,6])
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Amplitude (uV)')
    sns.despine()
    ax.set_title('ABR')
    fig.tight_layout()


def plot_PSTH(import_path = 'generated_ABR/'):
    
    print('>> Loading data: ',import_path)

    _dir_pckl = os.listdir(import_path)
    _sort_str = '.pckl'
    _dir_pckl = [x for x in _dir_pckl if x[-len(_sort_str):]==_sort_str]
    df_files = pd.DataFrame(_dir_pckl,columns=['filename'])
    df_files['import_name'] = import_path + df_files['filename']
    
    _filename = df_files['import_name'][0]
    print('> Import file: ',_filename)
    with open(_filename, 'rb') as fp:
        _loaded_list = pickle.load(fp)
    _df_psth,_sig_list,_sig_flt_list = _loaded_list
    
    print('> Plotting peri-stimulus time histogram')
    _obj_list = ['ANF','GBC','MNTB','LNTB','LSO','MSO','DNLL','IC']
    _cmap = mpl.cm.rainbow
    df_plot = _df_psth.copy()
    df_plot['Object'] = df_plot['Object'].apply(lambda x:x.split('_')[0])

    fig,ax = plt.subplots(figsize = [4,2],dpi = 300)

    for _i_obj,_obj in enumerate(_obj_list):
        _df = df_plot[df_plot['Object']==_obj].copy()
        _sig = np.mean(_df['PSTH'].to_numpy(),axis = 0)
        _time = np.arange(0,1,1/1e5)
        _time -= 0.5
        _time*=100
        _sig = smooth_filter(_sig)
        _sig /= 1.5e3
        _color = _cmap(_i_obj/len(_obj_list))
        ax.plot(_time,_sig,lw = 1,label = _obj,c= _color)

    ax.legend(fontsize = 'xx-small',framealpha = 0,bbox_to_anchor = [0.75,0.25],loc = 3)
    ax.set_xlim([0,8])
    ax.set_xticks([0,2,4,6,8])
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Spike counts')
    sns.despine()
    ax.set_title('PSTH')
    fig.tight_layout()






