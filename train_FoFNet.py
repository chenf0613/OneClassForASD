from cmath import tan
import sys
sys.path.append('./utils')
sys.path.append('./models')
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision import transforms
import numpy as np
import argparse
import os
from models.model import FoFNet
from utils.data_processing import FoFNet_Dataset, read_dataset, image_selection, loo_split
from glob import glob
from torchvision import utils as vutils


print(torch.version.cuda)
print(torch.__version__)
print(torch.cuda.is_available())
os.environ['CUDA_VISIBLE_DEVICES']='0'
device = torch.device("cuda:0")
print(torch.cuda.get_device_name(0))
# device = torch.device("cpu")
parser = argparse.ArgumentParser(description='Autism screening based on eye-tracking data')
parser.add_argument('--img_dir', type=str, default='./TrainingDataset/TrainingData/Images',
                    help='Directory to images')
parser.add_argument('--anno_dir', type=str, default='./TrainingDataset/TrainingData',
                    help='Directory to annotation files')
parser.add_argument('--fixmap_dir', type=str, default='./TrainingDataset/AdditionalData/TD_FoldFixMap',
                    help='Directory to fixation maps')
parser.add_argument('--backend', type=str, default='resnet', help='Backend for visual encoder')
parser.add_argument('--lr', type=float, default=1e-3, help='specify learning rate')
parser.add_argument('--checkpoint_path', type=str, default="./log", help='Directory for saving checkpoints')
parser.add_argument('--epoch', type=int, default=100, help='Specify maximum number of epoch')
parser.add_argument('--batch_size', type=int, default=10, help='Batch size')
parser.add_argument('--max_len', type=int, default=14, help='Maximum number of fixations for an image')
parser.add_argument('--hidden_size', type=int, default=512, help='Hidden size for RNN')
parser.add_argument('--clip', type=float, default=10, help='Gradient clipping')
parser.add_argument('--select_number', type=int, default=300, help='Number of images selected based on fisher score')
parser.add_argument('--n_fold', type=int, default=14,
                    help='Number of folds used in the K-fold validation, default 28 for leave-one-out')
parser.add_argument('--img_height', type=int, default=800, help='Image Height')
parser.add_argument('--img_width', type=int, default=800, help='Image Width')
args = parser.parse_args()

print(args.select_number)
transform = transforms.Compose([transforms.Resize((args.img_height, args.img_width)),
                                transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group['params']:
            param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(optimizer, epoch):
    "adatively adjust lr based on epoch"
    if epoch <= 0:
        lr = args.lr
    else:
        lr = args.lr * 0.5

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def main():
    backbone = 'resnet34'
    anno = read_dataset(args.anno_dir)
    valid_id = image_selection(anno, args.select_number)
    need_rerun = [i for i in range(1, 15)]
    for fold in range(1):
        if (fold+1) not in need_rerun:
            continue
        # train_data, val_data = loo_split(anno, fold)
        train_set = FoFNet_Dataset(args.img_dir, args.fixmap_dir, valid_id, args.img_height, args.img_width, transform, fold + 1)
        val_set = FoFNet_Dataset(args.img_dir, args.fixmap_dir, valid_id, args.img_height, args.img_width, transform, fold + 1)
        trainloader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
        valloader = torch.utils.data.DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

        model = FoFNet().to(device)

        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr,
                               weight_decay=1e-6)  # 5e-4

        def train(iteration):
            model.train()
            avg_loss = 0
            for j, (img, fixmap) in enumerate(trainloader):
                if len(img) < args.batch_size:
                    continue
                img, fixmap = Variable(img), Variable(fixmap)

                img = img.to(device)
                
                optimizer.zero_grad()#

                pred = model(img)
                fixmap = fixmap.to(device)
                fixmap = F.interpolate(fixmap, size=(pred.size(2), pred.size(3)), mode='bilinear')
                loss = F.binary_cross_entropy(pred, fixmap)
                loss.backward()
                if args.clip != -1:
                    clip_gradient(optimizer, args.clip)
                optimizer.step()
                avg_loss = (avg_loss * np.maximum(0, j) + loss.data.cpu().numpy()) / (j + 1)

                if (j+1) % 5 == 0:
                    print('training loss_fold_' + str(fold + 1)+ ' '+ str(avg_loss))
                iteration += 1

            return iteration

        def validation_loo(epoch):
            model.eval()
            pred_list = []
            fixmap_list = []
            with torch.no_grad():
                avg_pred = 0
                for j, (img, fixmap) in enumerate(valloader):
                    img, fixmap = Variable(img), Variable(fixmap)
                    img = img.to(device)
                    pred = model(img)
                    fixmap = fixmap.to(device)
                    fixmap = F.interpolate(fixmap, size=(pred.size(2), pred.size(3)), mode='bilinear')
                    loss = F.binary_cross_entropy(pred, fixmap)
                    loss = loss.data.cpu().numpy()
                    avg_pred = (avg_pred * np.maximum(0, j) + loss) / (j + 1)
                    pred_list.append(pred)
                    fixmap_list.append(fixmap)
                # print confidence of the correct prediction
                print('validation_loss_' + str(fold + 1)+' '+ str(avg_pred))
            return avg_pred, pred_list, fixmap_list

        print('Start %d-fold validation for fold %d' % (args.n_fold, fold + 1))
        iteration = 0
        best_loss = 1000
        if __name__ == '__main__':
            isfirst = True
            for epoch in range(args.epoch):
                if (epoch+1) % 25 == 0:
                    adjust_lr(optimizer,epoch)
                iteration = train(iteration)
                loss, pred_list, fixmap_list = validation_loo(epoch)
                if loss < best_loss:
                    best_loss = loss
                    print('now best loss is %f' % (best_loss))
                    torch.save(model.state_dict(), os.path.join(args.checkpoint_path, backbone + '_best_model_subj_' + str(args.select_number) + '_fold_' + str(fold+1)+ '.pth'))
                    # if isfirst:
                    #     fixmaps = torch.cat(fixmap_list, dim=0).clone().detach().to(torch.device('cpu'))
                    #     if not os.path.exists(os.path.join('log', 'pic', 'gt', str(args.select_number), str(fold+1))):
                    #         os.makedirs(os.path.join('log', 'pic', 'gt', str(args.select_number), str(fold+1)))
                    #     for i in range(len(fixmaps)):
                    #         vutils.save_image(fixmaps[i], os.path.join('log', 'pic', 'gt', str(args.select_number), str(fold+1),'fixmap'+str(i+1).zfill(3)+'.jpg'), value_range=(0,1))
                    #     isfirst = False
                        # torch.save(fixmaps[i], os.path.join('log', 'tensor', 'gt', str(i+1).zfill(3)+'.pt'))
                    preds = torch.cat(pred_list, dim=0).clone().detach().to(torch.device('cpu'))
                    if not os.path.exists(os.path.join('log','pic', str(args.select_number), str(fold+1))):
                        os.makedirs(os.path.join('log','pic', str(args.select_number), str(fold+1)))
                    for i in range(len(preds)):
                        # vutils.save_image(preds[i], os.path.join('log','pic', str(args.select_number), str(fold+1), 'preds'+str(i+1).zfill(3)+'.jpg'), value_range=(0,1))
                        vutils.save_image(preds[i], os.path.join('log','pic', str(args.select_number), str(fold+1), 'preds'+str(i+1).zfill(3)+'.jpg'))
                        # torch.save(preds[i], os.path.join('log', 'tensor', 'pred', str(i+1).zfill(3)+'.pt'))
                    
                    

main()
