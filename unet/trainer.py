'''
from https://github.com/XiaohangZhan/deocclusion/blob/master/trainer.py
Modified by S.Y. Noh (KWU CVLAB).
'''
import os
import time

import torch.distributed as dist
from torch.utils.data import DataLoader

import models
import utils
import datasets


class Trainer(object):
    def __init__(self, args):

        # get rank
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.exp_tag = args.model['exp_name']

        if self.rank == 0:
            # mkdir path
            os.makedirs(f'{args.exp_path}/{self.exp_tag}/events', exist_ok=True)
            os.makedirs(f'{args.exp_path}/{self.exp_tag}/images', exist_ok=True)
            os.makedirs(f'{args.exp_path}/{self.exp_tag}/logs', exist_ok=True)
            os.makedirs(f'{args.exp_path}/{self.exp_tag}/checkpoints', exist_ok=True)

            self.logger = utils.create_logger(
                    'global_logger',
                    f'{args.exp_path}/{self.exp_tag}/logs/log_train.txt')

        # create model
        self.model = models.__dict__[args.model['algo']](args.model, load_pretrain=args.load_pretrain, dist_model=True)

        # optionally resume from a checkpoint
        assert not (args.load_iter is not None and args.load_pretrain is not None), \
            "load_iter and load_pretrain are exclusive."

        if args.load_iter is not None:
            self.model.load_state(f"{args.exp_path}/{self.exp_tag}/checkpoints",
                                  args.load_iter, args.resume)
            self.start_iter = args.load_iter
        else:
            self.start_iter = 0

        self.curr_step = self.start_iter

        # lr scheduler & datasets
        trainval_class = datasets.__dict__[args.data['trainval_dataset']]

        if not args.validate:  # train
            self.lr_scheduler = utils.StepLRScheduler(
                self.model.optim,
                args.model['lr_steps'],
                args.model['lr_mults'],
                args.model['lr'],
                args.model['warmup_lr'],
                args.model['warmup_steps'],
                last_iter=self.start_iter - 1)

            train_dataset = trainval_class(args.data)
            train_sampler = utils.DistributedGivenIterationSampler(
                train_dataset,
                args.model['total_iter'],
                args.data['batch_size'],
                last_iter=self.start_iter - 1)
            self.train_loader = DataLoader(train_dataset,
                                           batch_size=args.data['batch_size'],
                                           shuffle=False,
                                           num_workers=args.data['workers'],
                                           pin_memory=False,
                                           sampler=train_sampler)
        self.args = args

    def _format_train_log(self, recorder, batch_time):
        total_iter = len(self.train_loader)
        parts = [
            f"Iter:[{self.curr_step}/{total_iter}]",
            f"Time:{batch_time.val:.3f}({batch_time.avg:.3f})",
        ]

        loss_term_width = self.args.trainer.get("loss_term_width", 34)

        for k, meter in recorder.items():
            term = f"{k}: {meter.val:.5f}({meter.avg:.5f})"
            parts.append(f"{term:<{loss_term_width}}")

        return "".join([parts[0], " ", parts[1], " "] + parts[2:]).rstrip()

    def run(self):
        # train
        self.train()

    def train(self):
        btime_rec = utils.AverageMeter(10)
        dtime_rec = utils.AverageMeter(10)
        recorder = {}
        for rec in self.args.trainer['loss_record']:
            recorder[rec] = utils.AverageMeter(10)

        self.model.switch_to('train')
        end = time.time()
            
        for i, inputs in enumerate(self.train_loader):
            self.curr_step = self.start_iter + i
            self.lr_scheduler.step(self.curr_step)

            # measure data loading time
            dtime_rec.update(time.time() - end)

            if self.args.model.get("task") == "rgb_refine":
                self.model.set_input_rgb_refine(*inputs)    ## RGB refine U-Net
            else:
                self.model.set_input_mask(*inputs)          ## mask completion U-Net

            loss_dict = self.model.step()
            for k in loss_dict.keys():
                recorder[k].update(utils.reduce_tensors(loss_dict[k]).item())

            btime_rec.update(time.time() - end)
            end = time.time()

            self.curr_step += 1

            # logging
            if self.rank == 0 and self.curr_step % self.args.trainer[
                    'print_freq'] == 0:
                self.logger.info(self._format_train_log(recorder, btime_rec))

            # save
            if (self.rank == 0 and
                (self.curr_step % self.args.trainer['save_freq'] == 0 or
                 self.curr_step == self.args.model['total_iter'])):
                self.model.save_state(
                    f"{self.args.exp_path}/{self.exp_tag}/checkpoints",
                    self.curr_step)
