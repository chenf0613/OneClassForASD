from PIL import Image
from torchvision import transforms
import os
import torch
import torch.nn.functional as F
import numpy as np

def similarity(single_fixmap_dir, fold_fixmap_dir, fold, img_height, img_width):
    trans = transforms.Compose([transforms.Resize((img_height, img_width)),transforms.ToTensor(),])
    simi_scores = []
    for img in range(1, 301):
        fold_fixmap = Image.open(os.path.join(fold_fixmap_dir, str(fold), str(img) + ".png"))
        fold_fixmap = trans(fold_fixmap).view(-1)
        pic_simi_scores = []
        people_num = len(os.listdir(os.path.join(single_fixmap_dir, str(img))))
        for people in range(1, 15):
            if people <= people_num and people != fold:
                single_fixmap = Image.open(os.path.join(single_fixmap_dir, str(img), str(img)+'_'+str(people)+'.png'))
                single_fixmap = trans(single_fixmap).view(-1)
                # simi = torch.cosine_similarity(fold_fixmap, single_fixmap, dim=0).item()
                simi = 1 / (1 + torch.norm(fold_fixmap - single_fixmap))
                pic_simi_scores.append(simi)
        simi_scores.append(np.mean(pic_simi_scores))
    simi_scores = torch.FloatTensor(simi_scores)
    return simi_scores

def similarity_consine(single_fixmap_dir, fold_fixmap_dir, fold, img_height, img_width):
    trans = transforms.Compose([transforms.Resize((img_height, img_width)),transforms.ToTensor(),])
    simi_scores = []
    for img in range(1, 301):
        fold_fixmap = Image.open(os.path.join(fold_fixmap_dir, str(fold), str(img) + ".png"))
        fold_fixmap = trans(fold_fixmap).view(-1)
        pic_simi_scores = []
        people_num = len(os.listdir(os.path.join(single_fixmap_dir, str(img))))
        for people in range(1, 15):
            if people <= people_num and people != fold:
                single_fixmap = Image.open(os.path.join(single_fixmap_dir, str(img), str(img)+'_'+str(people)+'.png'))
                single_fixmap = trans(single_fixmap).view(-1)
                simi = torch.cosine_similarity(fold_fixmap, single_fixmap, dim=0).item()
                # simi = 1 / (1 + torch.norm(fold_fixmap - single_fixmap))
                pic_simi_scores.append(simi)
        simi_scores.append(np.mean(pic_simi_scores))
    simi_scores = torch.FloatTensor(simi_scores)
    return simi_scores

def similarity_v2(svdd_data_tmp, svdd_label_tmp, svdd_img_tmp):
    svdd_data = dict()
    for i in range(300):
        svdd_data[i] = []
    for i in range(len(svdd_data_tmp)):
        if svdd_label_tmp[i] == 1:
            continue
        svdd_data[svdd_img_tmp[i].item()].append(svdd_data_tmp[i])
    
    simi_scores = []
    for img in range(300):
        pic_simi_scores = []
        fold_features = torch.stack(svdd_data[img], dim=0)
        fold_feature = torch.mean(fold_features, dim=0)
        for people in range(len(svdd_data[img])):
            # simi = torch.cosine_similarity(fold_feature, svdd_data[img][people], dim=0).item()
            simi = 1 / (1 + torch.norm(fold_feature - svdd_data[img][people]).item())
            pic_simi_scores.append(simi)
        simi_scores.append(np.mean(pic_simi_scores))
    simi_scores = torch.FloatTensor(simi_scores)
    return simi_scores

def similarity_zysort(single_fixmap_dir, fold_fixmap_dir, fold, img_height, img_width, valid_id, ctrl_name):
    trans = transforms.Compose([transforms.Resize((img_height, img_width)),transforms.ToTensor(),])
    simi_scores = []
    for img in range(1, 301):
        if img not in valid_id:
            simi_scores.append(0.0)
            continue
        fold_fixmap = Image.open(os.path.join(fold_fixmap_dir, str(img), 'TD_' + ctrl_name[fold] + ".png"))
        fold_fixmap = trans(fold_fixmap).view(-1)
        pic_simi_scores = []
        for people in range(len(ctrl_name)):
            if people != fold:
                single_fixmap = Image.open(os.path.join(single_fixmap_dir, str(img), ctrl_name[people] +'.png'))
                single_fixmap = trans(single_fixmap).view(-1)
                if torch.max(single_fixmap) == 0:
                    continue
                # simi = torch.cosine_similarity(fold_fixmap, single_fixmap, dim=0).item()
                simi = 1 / (1 + torch.norm(fold_fixmap - single_fixmap))
                pic_simi_scores.append(simi)
        simi_scores.append(np.mean(pic_simi_scores))
    simi_scores = torch.FloatTensor(simi_scores)
    return simi_scores

def similarity_vqa(anno_dict, single_fixmap_dir, fold_fixmap_dir, fold, img_height, img_width, ctrl_name):
    trans = transforms.Compose([transforms.Resize((img_height, img_width)),transforms.ToTensor(),])
    simi_scores = dict()
    
    for img in anno_dict.keys():
        fold_fixmap = Image.open(os.path.join(fold_fixmap_dir, str(img), 'TD_' + ctrl_name[fold] + ".png"))
        fold_fixmap = trans(fold_fixmap).view(-1)
        pic_simi_scores = []
        for people in range(len(ctrl_name)):
            if people != fold:
                single_fixmap = Image.open(os.path.join(single_fixmap_dir, str(img), ctrl_name[people] +'.png'))
                single_fixmap = trans(single_fixmap).view(-1)
                if torch.max(single_fixmap) == 0:
                    continue
                # simi = torch.cosine_similarity(fold_fixmap, single_fixmap, dim=0).item()
                simi = 1 / (1 + torch.norm(fold_fixmap - single_fixmap))
                pic_simi_scores.append(simi)
        simi_scores[img] = (np.mean(pic_simi_scores))
    return simi_scores