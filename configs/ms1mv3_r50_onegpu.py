from easydict import EasyDict as edict

# make training faster
# our RAM is 256G
# mount -t tmpfs -o size=140G  tmpfs /train_tmp

config = edict()
config.margin_list = (1.0, 0.5, 0.0)
config.network = "r50" #resnet50
config.resume = False
config.output = "work_dirs/entrenamientoFrankR50_Test"
config.embedding_size = 512
config.sample_rate = 1.0
config.fp16 = True
config.batch_size = 128
config.optimizer = "sgd"
config.lr = 0.1
config.momentum = 0.9
config.weight_decay = 0.0005
config.verbose = 300 #validar
config.frequent = 10
config.dali = False
#config.rec = "/train_tmp/ms1m-retinaface-t1"
config.rec = "/home/debian/master/EntrenamientoFrank"
config.num_classes = 2000
config.num_image = 144000
config.num_epoch = 10
config.warmup_epoch = 0
config.val_targets = ['lfw', 'cfp_fp', "agedb_30"]
config.total_batch_size = 1024
config.warmup_step = 0
config.total_step = 101160