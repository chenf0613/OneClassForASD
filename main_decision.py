import sys
sys.path.append('./utils')
sys.path.append('./models')
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision import transforms
import numpy as np
import argparse
import os
from models.model import FoFNet_VGG16, DeepSVDDNet
# from model import FoFNet 
from asd_svdd_data_processing import sad_Classification_Dataset
from utils.data_processing import  SVDD_Dataset, read_dataset, image_selection, loo_split_oneclassification
from glob import glob
from utils.uncertain import similarity
from datetime import datetime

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
parser.add_argument('--single_fixmap_dir', type=str, default='./TrainingDataset/AdditionalData/TD_SingleFixMap',
                    help='Directory to single fixation maps')
parser.add_argument('--fold_fixmap_dir', type=str, default='./TrainingDataset/AdditionalData/TD_FoldFixMap',
                    help='Directory to fold fixation maps')
parser.add_argument('--backend', type=str, default='resnet', help='Backend for visual encoder')
parser.add_argument('--lr', type=float, default=1e-5, help='specify learning rate')
parser.add_argument('--checkpoint_path', type=str, default="./log", help='Directory for saving checkpoints')
parser.add_argument('--epoch', type=int, default=500, help='Specify maximum number of epoch')
parser.add_argument('--batch_size', type=int, default=5, help='Batch size')
parser.add_argument('--max_len', type=int, default=12, help='Maximum number of fixations for an image')
parser.add_argument('--hidden_size', type=int, default=512, help='Hidden size for RNN')
parser.add_argument('--clip', type=float, default=10, help='Gradient clipping')
parser.add_argument('--select_number', type=int, default=300, help='Number of images selected based on fisher score')
parser.add_argument('--n_fold', type=int, default=14,
                    help='Number of folds used in the K-fold validation, default 28 for leave-one-out')
parser.add_argument('--img_height', type=int, default=800, help='Image Height')
parser.add_argument('--img_width', type=int, default=800, help='Image Width')
parser.add_argument('--objective', type=str, default='soft-boundary', help='soft-boundary or one-class')
parser.add_argument('--warm_up_n_epochs', type=int, default=10, help='warm_up_n_epochs')
parser.add_argument('--weight_decay', type=float, default=1e-6, help='weight_decay')
parser.add_argument('--lr_adjust', type=int, default=50, help='lr_adjust')

args = parser.parse_args()

transform = transforms.Compose([transforms.Resize((args.img_height, args.img_width)),
                                transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def init_center_c(train_loader, net, out_dim=128, eps=0.1):
        """Initialize hypersphere center c as the mean from an initial forward pass on the data."""
        n_samples = 0
        c = torch.zeros(out_dim, device=device)

        net.eval()
        with torch.no_grad():
            for data in train_loader:
                # get the inputs of the batch
                inputs, _ = data
                inputs = inputs.to(device)
                outputs = net(inputs)
                n_samples += outputs.shape[0]
                c += torch.sum(outputs, dim=0)

        c /= n_samples

        # If c_i is too close to 0, set to +-eps. Reason: a zero unit can be trivially matched with zero weights.
        c[(abs(c) < eps) & (c < 0)] = -eps
        c[(abs(c) < eps) & (c > 0)] = eps

        return c
def get_radius(dist: torch.Tensor, nu: float):
    """Optimally solve for radius R via the (1-nu)-quantile of distances."""
    return np.quantile(np.sqrt(dist.clone().data.cpu().numpy()), 1 - nu)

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
    anno = read_dataset(args.anno_dir)
    # valid_id = image_selection(anno, args.select_number)
    overall_acc = []
 
    for fold in range(args.n_fold): # args.n_fold
        simi_scores = similarity(args.single_fixmap_dir, args.fold_fixmap_dir, fold+1, args.img_height, args.img_width)
        topValue, valid_id = torch.topk(simi_scores, args.select_number)
        valid_id.add_(1)

        train_data, val_data = loo_split_oneclassification(anno, fold)        
        train_set = sad_Classification_Dataset(args.img_dir, train_data, valid_id, args.max_len, args.img_height, args.img_width, transform, scale=16)
        val_set = sad_Classification_Dataset(args.img_dir, val_data, valid_id, args.max_len, args.img_height, args.img_width, transform, is_Train=False, scale=16)
        trainloader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
        valloader = torch.utils.data.DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

        FoFmodel = FoFNet_VGG16().to(device)        
        FoFmodel.load_state_dict(torch.load(os.path.join(args.checkpoint_path, 'vgg16_best_model_subj_300_fold_' + str(fold+1) + '.pth')))      
        FoFmodel.eval()

        svdd_data = []
        svdd_label = []
        svdd_peo = []
        svdd_img = []
        for j, (img, fix, label, peo, img_id) in enumerate(trainloader):    
            img = img.float()          
            img = Variable(img)
            img = img.to(device)
            with torch.no_grad():
                pred = FoFmodel(img)#prediction
                DNNfeature = FoFmodel.featuremap
                b, c, h, w = DNNfeature.size()
                DNNfeature = DNNfeature.view(b, c, -1)
                fix = fix.view(fix.size(0), 1, fix.size(1))
                fix = fix.expand(fix.size(0), c, fix.size(2)).to(device)
                if(torch.max(fix) >= 2500):
                    print(torch.max(fix))
                # import pdb; pdb.set_trace()
                # max_index = h * w - 1
                # if torch.max(fix) > max_index:
                  # print(f"Fix contains out of bounds index: {torch.max(fix)}")
                  # fix = torch.clamp(fix, 0, max_index) 
                DNNfeature = DNNfeature.gather(2, fix)
                pool = nn.AvgPool1d(2,2)
                DNNfeature = pool(DNNfeature)
                DNNfeature = DNNfeature.view(b, -1)                
                # print(DNNfeature.shape)
                svdd_data.append(DNNfeature)
                svdd_label.append(label)
                svdd_peo.append(peo)
                svdd_img.append(img_id)
        svdd_data_tmp = torch.cat(svdd_data, dim=0)
        svdd_label_tmp = torch.cat(svdd_label, dim=0)
        svdd_peo_tmp = torch.cat(svdd_peo, dim=0)
        svdd_img_tmp = torch.cat(svdd_img, dim=0)
        svdd_data, svdd_label = [], []
        lasti = 0
        lastp = svdd_peo_tmp[0]
        lastl = svdd_label_tmp[0]
        for i in range(len(svdd_data_tmp)):
            if not (svdd_peo_tmp[i] == lastp and svdd_label_tmp[i] == lastl):
                weight = simi_scores[svdd_img_tmp[lasti:i]]
                weight = F.softmax(weight, dim=0).to(device)
                weighted_svdd_data = torch.matmul(weight, svdd_data_tmp[lasti:i])
                svdd_data.append(weighted_svdd_data)
                svdd_label.append(lastl)
                lasti = i
                lastp = svdd_peo_tmp[i]
                lastl = svdd_label_tmp[i]
        weight = simi_scores[svdd_img_tmp[lasti:len(svdd_data_tmp)]]
        weight = F.softmax(weight, dim=0).to(device)
        weighted_svdd_data = torch.matmul(weight, svdd_data_tmp[lasti:len(svdd_data_tmp)])
        svdd_data.append(weighted_svdd_data)
        svdd_label.append(lastl)
        trainsvdd_set = SVDD_Dataset(svdd_data, svdd_label)
        trainsvddloader = torch.utils.data.DataLoader(trainsvdd_set, batch_size=32, shuffle=True, num_workers=0)
        svdd_data = []
        svdd_label = []
        svdd_peo = []
        svdd_img = []
        for j, (img, fix, label, peo, img_id) in enumerate(valloader):                
            img = Variable(img)
            img = img.to(device)
            with torch.no_grad():
                pred = FoFmodel(img)#prediction
                DNNfeature = FoFmodel.featuremap
                b, c, h, w = DNNfeature.size()
                DNNfeature = DNNfeature.view(b, c, -1)
                fix = fix.view(fix.size(0), 1, fix.size(1))
                fix = fix.expand(fix.size(0), c, fix.size(2)).to(device)
                if(torch.max(fix) >= 2500):
                    print(torch.max(fix))
                DNNfeature = DNNfeature.gather(2, fix)
                pool = nn.AvgPool1d(2,2)
                DNNfeature = pool(DNNfeature)
                DNNfeature = DNNfeature.view(b, -1)                
                svdd_data.append(DNNfeature)
                svdd_label.append(label)
                svdd_peo.append(peo)
                svdd_img.append(img_id)
        svdd_data_tmp = torch.cat(svdd_data,dim=0)
        svdd_label_tmp = torch.cat(svdd_label,dim=0)
        svdd_peo_tmp = torch.cat(svdd_peo,dim=0)
        svdd_img_tmp = torch.cat(svdd_img, dim=0)
        svdd_data, svdd_label = [], []
        lasti = 0
        lastp = svdd_peo_tmp[0]
        lastl = svdd_label_tmp[0]
        for i in range(len(svdd_data_tmp)):
            if not (svdd_peo_tmp[i] == lastp and svdd_label_tmp[i] == lastl):
                weight = simi_scores[svdd_img_tmp[lasti:i]]
                weight = F.softmax(weight, dim=0).to(device)
                weighted_svdd_data = torch.matmul(weight, svdd_data_tmp[lasti:i])
                svdd_data.append(weighted_svdd_data)
                svdd_label.append(lastl)
                lasti = i
                lastp = svdd_peo_tmp[i]
                lastl = svdd_label_tmp[i]
        weight = simi_scores[svdd_img_tmp[lasti:len(svdd_data_tmp)]]
        weight = F.softmax(weight, dim=0).to(device)
        weighted_svdd_data = torch.matmul(weight, svdd_data_tmp[lasti:len(svdd_data_tmp)])
        svdd_data.append(weighted_svdd_data)
        svdd_label.append(lastl)
        valsvdd_set = SVDD_Dataset(svdd_data, svdd_label)
        valsvddloader = torch.utils.data.DataLoader(valsvdd_set, batch_size=32, shuffle=False, num_workers=0)
        for out_channal_dim in range(1, 11):
            out_channal = 100 * out_channal_dim
            fw = open(os.path.join('log', 'txt', 'daf'+str(args.select_number), str(fold+1)+'daf_outdim_'+str(out_channal)+'.txt'),'w')
            svdd_net = DeepSVDDNet(hidden_channal=4096, out_channal=out_channal).to(device)
            optimizer = optim.Adam(svdd_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            c = init_center_c(trainsvddloader, svdd_net, out_dim=out_channal)
            r = torch.tensor(0.0).to(device)
            nu = 0.0001
            def train(epoch, r):
                svdd_net.train()
                loss_epoch = 0.0
                n_batches = 0
                for data in trainsvddloader:
                    inputs, _ = data
                    inputs = inputs.to(device)

                    # Zero the network parameter gradients
                    optimizer.zero_grad()

                    # Update network parameters via backpropagation: forward + backward + optimize
                    outputs = svdd_net(inputs)
                    dist = torch.sum((outputs - c) ** 2, dim=1)
                    if args.objective == 'soft-boundary':
                        scores = dist - r ** 2
                        loss = r ** 2 + (1 / nu) * torch.mean(torch.max(torch.zeros_like(scores), scores))
                    else:
                        loss = torch.mean(dist)
                    loss.backward()
                    optimizer.step()

                    # Update hypersphere radius R on mini-batch distances
                    if (args.objective == 'soft-boundary') and (epoch >= args.warm_up_n_epochs):
                        r = get_radius(dist, nu)

                    loss_epoch += loss.item()
                    n_batches += 1

                # log epoch statistics
                print('  Epoch {}  Loss: {:.8f}'.format(epoch + 1, loss_epoch / n_batches))
                if (epoch+1) % 10 == 0:
                    fw.write('  Epoch {}  Loss: {:.8f}\n'.format(epoch + 1, loss_epoch / n_batches))
                return r

                

            def validation_loo(epoch, r):
                svdd_net.eval()
                with torch.no_grad():
                    score_list=[]
                    label_list=[]
                    for data in valsvddloader:
                        inputs, labels = data
                        inputs = inputs.to(device)

                        # Update network parameters via backpropagation: forward + backward + optimize
                        outputs = svdd_net(inputs)
                        dist = torch.sum((outputs - c) ** 2, dim=1)
                        if args.objective == 'soft-boundary':
                            scores = dist - r ** 2
                        else:
                            scores = dist
                        score_list.append(scores)
                        label_list.append(labels)

                    # log epoch statistics
                    scores = torch.cat(score_list, dim=0)
                    labels = torch.cat(label_list, dim=0)
                    print('Epoch {}, r: {:.8f}'.format(epoch+1, r))
                    fw.write('Epoch {}, r: {:.8f}\n'.format(epoch+1, r))
                    acc = 0
                    for i in range(len(scores)):
                        if labels[i] == 0:
                            print('  ctrl(neg)  score: {:.8f}'.format(scores[i]))
                            fw.write('  ctrl(neg)  score: {:.8f}\n'.format(scores[i]))
                            if(scores[i] <= 0):
                                acc += 1
                        else:
                            print('  asd(pos)  score: {:.8f}'.format(scores[i]))
                            fw.write('  asd(pos)  score: {:.8f}\n'.format(scores[i]))
                            if(scores[i] > 0):
                                acc += 1
                    acc /= valsvdd_set.__len__()
                    print('  all acc:{}'.format(acc))
                    fw.write('  all acc:{}\n'.format(acc))
                return acc
            print('Start %d-fold validation for fold %d' % (args.n_fold, fold + 1))
            
            best_acc = 0
            if __name__ == '__main__':
                for epoch in range(args.epoch):
                    if (epoch+1) % args.lr_adjust == 0:
                        adjust_lr(optimizer,epoch)
                    r = train(epoch, r)
                    if (epoch+1) % 5 == 0:
                        acc = validation_loo(epoch, r)
                        if acc > best_acc:
                            best_acc = acc
                            # torch.save(model.state_dict(),
                            #             os.path.join(args.checkpoint_path, 'best_model_subj_' + str(fold + 1) + '.pth'))
            fw.close()

start = datetime.now()
main()
end = datetime.now()
print(end-start)
