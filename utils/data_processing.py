from PIL import Image
import os
import cv2
import numpy as np
import torch.utils.data as data
from torchvision import transforms
import torch
import pandas as pd
import operator
from glob import glob


def read_dataset(anno_path):
    anno_dict = dict()
    max_len = dict()
    # Saliency4ASD has 300 images
    for i in range(1, 301):
        img = cv2.imread(os.path.join(anno_path, 'Images', str(i) + '.png'))
        y_lim, x_lim, _ = img.shape
        anno_dict[i] = dict()
        anno_dict[i]['img_size'] = [y_lim, x_lim]
        asd = pd.read_csv(os.path.join(anno_path, 'ASD', 'ASD_scanpath_' + str(i) + '.txt'))
        ctrl = pd.read_csv(os.path.join(anno_path, 'TD', 'TD_scanpath_' + str(i) + '.txt'))
        group_name = ['ctrl', 'asd']
        for flag, group in enumerate([ctrl, asd]):
            anno_dict[i][group_name[flag]] = dict()
            anno_dict[i][group_name[flag]]['fixation'] = []
            anno_dict[i][group_name[flag]]['duration'] = []
            cur_idx = list(group['Idx'])
            cur_x = list(group[' x'])
            cur_y = list(group[' y'])
            cur_dur = list(group[' duration'])
            tmp_fix = []
            tmp_dur = []
            for j in range(len(cur_idx)):
                # finish loading data for one subject
                if cur_idx[j] == 0 and j != 0:
                    anno_dict[i][group_name[flag]]['fixation'].append(tmp_fix)
                    anno_dict[i][group_name[flag]]['duration'].append(tmp_dur)
                    tmp_fix = []
                    tmp_dur = []
                tmp_fix.append([cur_y[j], cur_x[j]])
                tmp_dur.append(cur_dur[j])
            # save data of the last subject
            anno_dict[i][group_name[flag]]['fixation'].append(tmp_fix)
            anno_dict[i][group_name[flag]]['duration'].append(tmp_dur)

    return anno_dict

def loo_split(anno_dict, subj_id, asd_num):
    train_dict = dict()
    val_dict = dict()
    # Saliency4ASD dataset has 14 Controls and 14 ASDs
    if subj_id >= asd_num:  # ctrl
        subj_id -= asd_num
        cur_group = 1
    else:
        cur_group = 0  # asd

    group_name = ['asd', 'ctrl']

    for k in anno_dict.keys():
        if subj_id + 1 > len(anno_dict[k][group_name[cur_group]]['fixation']):
            train_dict[k] = anno_dict[k]  # current image does not have enough data, thus skipped for splitting
        else:
            train_dict[k] = dict()
            val_dict[k] = dict()
            # contructing data for the opposite group (no need for splitting)
            train_dict[k]['img_size'] = val_dict[k]['img_size'] = anno_dict[k]['img_size']
            train_dict[k][group_name[1 - cur_group]] = anno_dict[k][group_name[1 - cur_group]]
            val_dict[k][group_name[1 - cur_group]] = dict()
            val_dict[k][group_name[1 - cur_group]]['fixation'] = []
            val_dict[k][group_name[1 - cur_group]]['duration'] = []

            # constructing data for the current group (split into train/val for leave-one-out validation)
            train_dict[k][group_name[cur_group]] = dict()
            val_dict[k][group_name[cur_group]] = dict()

            # splitting based on the relative position of the hold-out subjects
            if subj_id + 1 == len(anno_dict[k][group_name[cur_group]]['fixation']):
                train_dict[k][group_name[cur_group]]['fixation'] = anno_dict[k][group_name[cur_group]]['fixation'][
                                                                   :subj_id]
                train_dict[k][group_name[cur_group]]['duration'] = anno_dict[k][group_name[cur_group]]['duration'][
                                                                   :subj_id]
            else:
                left_fix = anno_dict[k][group_name[cur_group]]['fixation'][:subj_id]
                right_fix = anno_dict[k][group_name[cur_group]]['fixation'][(subj_id + 1):]
                if len(left_fix) > 0 and not isinstance(left_fix[0], list):
                    left_fix = [left_fix]
                if len(right_fix) > 0 and not isinstance(right_fix[0], list):
                    right_fix = [right_fix]

                left_dur = anno_dict[k][group_name[cur_group]]['duration'][:subj_id]
                right_dur = anno_dict[k][group_name[cur_group]]['duration'][(subj_id + 1):]
                if len(left_dur) > 0 and not isinstance(left_dur[0], list):
                    left_dur = [left_dur]
                if len(right_dur) > 0 and not isinstance(right_dur[0], list):
                    right_dur = [right_dur]

                train_dict[k][group_name[cur_group]]['fixation'] = left_fix + right_fix
                train_dict[k][group_name[cur_group]]['duration'] = left_dur + right_dur

            val_dict[k][group_name[cur_group]]['fixation'] = [anno_dict[k][group_name[cur_group]]['fixation'][subj_id]]
            val_dict[k][group_name[cur_group]]['duration'] = [anno_dict[k][group_name[cur_group]]['duration'][subj_id]]

    return train_dict, val_dict

def loo_split_oneclassification(anno_dict, subj_id):
    train_dict = dict()
    val_dict = dict()
    # Saliency4ASD dataset has 14 Controls and 14 ASDs
    cur_group = 1  # ctrl

    group_name = ['ctrl']

    for k in anno_dict.keys():
        if subj_id + 1 > len(anno_dict[k]['ctrl']['fixation']):
            # current image does not have enough data, thus skipped for splitting
            train_dict[k] = dict()
            val_dict[k] = dict()
            train_dict[k]['img_size'] = val_dict[k]['img_size'] = anno_dict[k]['img_size']
            train_dict[k]['ctrl'] = dict()
            train_dict[k]['ctrl']['fixation'] = anno_dict[k]['ctrl']['fixation'] 
            train_dict[k]['ctrl']['duration'] = anno_dict[k]['ctrl']['duration'] 

            val_dict[k]['ctrl'] = dict()
            val_dict[k]['ctrl']['fixation'] = []
            val_dict[k]['ctrl']['duration'] = []

        else:
            train_dict[k] = dict()
            val_dict[k] = dict()
            # contructing data for the opposite group (no need for splitting)
            train_dict[k]['img_size'] = val_dict[k]['img_size'] = anno_dict[k]['img_size']
            

            # constructing data for the current group (split into train/val for leave-one-out validation)
            train_dict[k]['ctrl'] = dict()
            val_dict[k]['ctrl'] = dict()

            # splitting based on the relative position of the hold-out subjects
            if subj_id + 1 == len(anno_dict[k]['ctrl']['fixation']):
                train_dict[k]['ctrl']['fixation'] = anno_dict[k]['ctrl']['fixation'][:subj_id]
                train_dict[k]['ctrl']['duration'] = anno_dict[k]['ctrl']['duration'][:subj_id]
            else:
                left_fix = anno_dict[k]['ctrl']['fixation'][:subj_id]
                right_fix = anno_dict[k]['ctrl']['fixation'][(subj_id + 1):]
                if len(left_fix) > 0 and not isinstance(left_fix[0], list):
                    left_fix = [left_fix]
                if len(right_fix) > 0 and not isinstance(right_fix[0], list):
                    right_fix = [right_fix]

                left_dur = anno_dict[k]['ctrl']['duration'][:subj_id]
                right_dur = anno_dict[k]['ctrl']['duration'][(subj_id + 1):]
                if len(left_dur) > 0 and not isinstance(left_dur[0], list):
                    left_dur = [left_dur]
                if len(right_dur) > 0 and not isinstance(right_dur[0], list):
                    right_dur = [right_dur]

                train_dict[k]['ctrl']['fixation'] = left_fix + right_fix
                train_dict[k]['ctrl']['duration'] = left_dur + right_dur

            val_dict[k]['ctrl']['fixation'] = [anno_dict[k]['ctrl']['fixation'][subj_id]]
            val_dict[k]['ctrl']['duration'] = [anno_dict[k]['ctrl']['duration'][subj_id]]
        val_dict[k]['asd'] = anno_dict[k]['asd']
    return train_dict, val_dict

def image_selection(train_set, select_number=100):
    fisher_score = dict()
    for img in train_set.keys():
        asd_fix = train_set[img]['asd']['fixation']
        asd_dur = train_set[img]['asd']['duration']
        ctrl_fix = train_set[img]['ctrl']['fixation']
        ctrl_dur = train_set[img]['ctrl']['duration']
        img_size = train_set[img]['img_size']
        stat = [[] for _ in range(2)]

        # calculate the fisher score to select discriminative images
        for group, data in enumerate([(asd_fix, asd_dur), (ctrl_fix, ctrl_dur)]):
            cur_fix, cur_dur = data
            for i in range(len(cur_fix)):
                for j in range(len(cur_fix[i])):
                    y, x = cur_fix[i][j]
                    dist = np.sqrt((y - img_size[0] / 2) ** 2 + (x - img_size[1] / 2) ** 2)
                    dur = cur_dur[i][j]
                    stat[group].append([y, x, dist, dur])
        pos = np.array(stat[0])
        neg = np.array(stat[1])
        fisher = (np.mean(pos, axis=0) - np.mean(neg, axis=0)) ** 2 / (
                    np.std(pos, axis=0) ** 2 + np.std(pos, axis=0) ** 2)  # fisher score
        fisher_score[img] = np.mean(fisher)

    # selecting the images by fisher score
    sorted_score = sorted(fisher_score.items(), key=operator.itemgetter(1))
    sorted_score.reverse()
    selected_img = []
    for i in range(select_number):
        selected_img.append(sorted_score[i][0])

    return selected_img


class Classification_Dataset(data.Dataset):
    def __init__(self, img_dir, data, valid_id, max_len, img_height, img_width, transform,  is_Train=True):
        self.img_dir = img_dir
        self.is_Train = is_Train
        self.initial_dataset(data, valid_id)
        self.max_len = max_len
        self.transform = transform
        self.img_height = img_height
        self.img_width = img_width

    def initial_dataset(self, data, valid_id):
        self.fixation = []
        self.label = []
        self.img_id = []
        self.img_size = []
        if self.is_Train:
            curgroup = ['ctrl']
        else:
            curgroup = ['ctrl', 'asd']
        for group_label, group in enumerate(curgroup):
            if self.is_Train:
                peonum = 13
            elif group is 'asd':
                peonum = 14
            else:
                peonum = 1
            for peo in range(peonum):
                for img_id in data.keys():
                    if not img_id in valid_id:
                        continue         
                    if peo < len(data[img_id][group]['fixation']):
                        self.fixation.append(data[img_id][group]['fixation'][peo])   
                    else:
                        self.fixation.append([])
                    self.img_id.append(os.path.join(self.img_dir, str(img_id) + '.png'))
                    self.label.append(group_label)
                    self.img_size.append(data[img_id]['img_size'])

    def get_fix(self, idx):
        fixs = self.fixation[idx]
        y_lim, x_lim = self.img_size[idx]
        fixation = []
        invalid = 0
        # only consider the first k fixations
        for i in range(self.max_len):
            if i + 1 <= len(fixs):
                y_fix, x_fix = fixs[i]
                y_fix, x_fix = y_fix - 1, x_fix - 1
                x_fix = int(x_fix  * (self.img_width / float(x_lim)) / 16)
                y_fix = int(y_fix * (self.img_height / float(y_lim)) / 16)
                if x_fix >= 0 and y_fix >= 0:
                    if(y_fix * int(self.img_height/16) + x_fix >= 2500):
                        print(y_fix * int(self.img_height/16) + x_fix)
                    fixation.append(y_fix * int(self.img_height/16) + x_fix)  # get the corresponding index of fixation on the downsampled feature map
                else:
                    invalid += 1
            else:
                fixation.append(0)  # pad if necessary
        for i in range(invalid):
            fixation.append(0)
        # fixation = torch.from_numpy(np.array(fixation).astype('int'))
        return torch.tensor(fixation, dtype=torch.long)

    def __getitem__(self, index):
        img = Image.open(self.img_id[index])
        if self.transform is not None:
            img = self.transform(img)
        fixation = self.get_fix(index)
        return img, fixation, self.label[index]
        

    def __len__(self, ):
        return len(self.fixation)


class FoFNet_Dataset(data.Dataset):
    def __init__(self, img_dir, fixmap_dir, valid_id, img_height, img_width, transform, fold):
        self.img_dir = img_dir
        self.fixmap_dir = fixmap_dir
        self.img_id = []
        self.fixmap_id = []
        self.img_height = img_height
        self.img_width = img_width
        self.transform = transform
        for i in range(1, 301):
            if not i in valid_id:
                continue
            self.img_id.append(os.path.join(self.img_dir, str(i) + '.png'))
            self.fixmap_id.append(os.path.join(self.fixmap_dir, str(fold), str(i) + '.png'))

    def __getitem__(self, index):
        img = Image.open(self.img_id[index])
        img = self.transform(img)
        fixmap = Image.open(self.fixmap_id[index])
        trans = transforms.Compose([transforms.Resize((self.img_height, self.img_width)),transforms.ToTensor()])
        fixmap = trans(fixmap)
        return img, fixmap

    def __len__(self):
        return len(self.img_id)

class SVDD_Dataset(data.Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label
    def __getitem__(self, index):
        return self.data[index], self.label[index]
    def __len__(self):
        return len(self.label)