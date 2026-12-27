import csv

def save_history(history, directory):
    with open(f"{directory}/history.csv", "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(['model', 'epoch', 'train_loss', 'validation_loss', 'train_time', 'validation_time'])
        loss_info = history[name]['loss']
        time_info = history[name]['time']
        for name in history:
            for i in range(len(history[name]['train'])):
                writer.writerow([name, i+1, loss_info['train'][i], loss_info['validate'][i], time_info['train'][i], time_info['validate'][i]])