import torch
from torch.optim import Adam
from metrics import SNR, SNR_improvement, CC, Pvalue, RRMSE, RRMSE_s, get_PSD
from tqdm import tqdm

def train(model, config, train_loader, device, valid_loader=None, valid_epoch_interval=5, foldername=""):
    optimizer = Adam(model.parameters(), lr=config["lr"])


    if foldername != "":
        output_path = foldername + "/model.pth"
        final_path = foldername + "/final.pth"

    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1500, gamma=.1, verbose=True
    )

    best_valid_loss = 1e10

    for epoch_no in range(config["epochs"]):
        avg_loss = 0
        count = 0
        model.train()

        for batch_no, (clean_batch, noisy_batch) in tqdm(enumerate(train_loader, start=1)):
            clean_batch, noisy_batch = clean_batch.to(device), noisy_batch.to(device)
            optimizer.zero_grad()

            loss = model(clean_batch, noisy_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            avg_loss += loss.item()
            count += 1


        lr_scheduler.step()

        if valid_loader is not None and (epoch_no + 1) % valid_epoch_interval == 0:
            model.eval()
            avg_loss_valid = 0
            with torch.no_grad():
                cnt = 0
                cc_total = 0
                rrmse_total = 0
                rrmse_s_total = 0
                for batch_no, (clean_batch, noisy_batch) in tqdm(enumerate(valid_loader, start=1)):
                    clean_batch, noisy_batch = clean_batch.to(device), noisy_batch.to(device)
                    loss = model(clean_batch, noisy_batch)
                    avg_loss_valid += loss.item()

                    #! 推理阶段
                    denoise_batch = model.denoising(noisy_batch)

                    cc_total += CC(denoise_batch.cpu().detach().numpy(), clean_batch.cpu().detach().numpy())
                    rrmse_total += RRMSE(denoise_batch.cpu().detach().numpy(), clean_batch.cpu().detach().numpy())
                    rrmse_s_total += RRMSE_s(denoise_batch.cpu().detach().numpy(), clean_batch.cpu().detach().numpy())
                    cnt += 1
                cc_avg = cc_total / cnt  # 计算平均cc
                rrmse_avg = rrmse_total / cnt  # 计算平均rrmse
                rrmse_s_avg = rrmse_s_total / cnt  # 计算平均rrmse_s
                print(f'Epoch : {epoch_no} Test : Average CC: {cc_avg}, Average RRMSE: {rrmse_avg}, Average RRMSE_s: {rrmse_s_avg}\n')  # 打印测试集的平均MSE和平均cc
                # 将打印信息写入文件
                with open(foldername + "/log.txt", "a") as f:
                    f.write(f'Epoch : {epoch_no} Test : Average CC: {cc_avg}, Average RRMSE: {rrmse_avg}, Average RRMSE_s: {rrmse_s_avg}\n')  # 打印测试集的平均MSE和平均cc

            if best_valid_loss > avg_loss_valid / batch_no:
                best_valid_loss = avg_loss_valid / batch_no
                print("\n best loss is updated to ", avg_loss_valid / batch_no, "at", epoch_no, )

                if foldername != "":
                    torch.save(model.state_dict(), output_path)


    torch.save(model.state_dict(), final_path)