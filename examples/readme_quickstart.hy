(require lispyn.macros [defnetwork deftrain-step collect-epochs])
(import torch)
(torch.manual_seed 42)

(defnetwork regressor [2]
  (linear 8)
  (relu)
  (linear 1))

(setv model (regressor))
(setv optimizer (torch.optim.Adam (.parameters model) :lr 0.05))
(setv criterion (torch.nn.MSELoss))
(setv x (torch.tensor [[0.0 0.0] [0.0 1.0] [1.0 0.0] [1.0 1.0]]))
(setv y (torch.tensor [[0.0] [1.0] [1.0] [2.0]]))

(deftrain-step train-one model optimizer criterion)
(setv losses (collect-epochs epoch 20 (train-one x y)))
(print losses)
