
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

def generate_all_figures(trainer, train_dataset, val_dataset, tokenizer,
                         true_labels, pred_labels, save_dir,
                         train_df=None, val_df=None):
    figdir=os.path.join(save_dir,"figures"); os.makedirs(figdir,exist_ok=True)
    logs=trainer.state.log_history
    # helper
    def plot_metric(key,title,ylabel,fname):
        xs=[]; ys=[]
        for l in logs:
            if key in l:
                xs.append(l.get("epoch",l.get("step")))
                ys.append(l[key])
        if ys:
            plt.figure(figsize=(6,4))
            plt.plot(xs,ys,marker="o")
            plt.title(title); plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.grid(True)
            plt.savefig(os.path.join(figdir,fname),dpi=300,bbox_inches="tight"); plt.close()

    #1 loss
    ts,tl,es,el=[],[],[],[]
    for l in logs:
        if "loss" in l: ts.append(l["step"]); tl.append(l["loss"])
        if "eval_loss" in l: es.append(l["step"]); el.append(l["eval_loss"])
    plt.figure(figsize=(6,4)); plt.plot(ts,tl,label="train"); plt.plot(es,el,label="val",marker="o"); plt.legend(); plt.grid(True)
    plt.title("Loss"); plt.savefig(os.path.join(figdir,"loss_curve.png"),dpi=300,bbox_inches="tight"); plt.close()

    #2-6
    plot_metric("eval_accuracy","Validation Accuracy","Accuracy","accuracy_curve.png")
    plot_metric("eval_f1","Validation F1","F1","f1_curve.png")
    plot_metric("eval_precision","Validation Precision","Precision","precision_curve.png")
    plot_metric("eval_recall","Validation Recall","Recall","recall_curve.png")
    plot_metric("learning_rate","Learning Rate","LR","learning_rate.png")

    #7 confusion
    cm=confusion_matrix(true_labels,pred_labels)
    plt.figure(figsize=(5,5)); plt.imshow(cm)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j,i,str(cm[i,j]),ha="center",va="center")
    plt.xticks(range(3),["Law","Decree","Circular"]); plt.yticks(range(3),["Law","Decree","Circular"])
    plt.title("Confusion Matrix"); plt.colorbar()
    plt.savefig(os.path.join(figdir,"confusion_matrix.png"),dpi=300,bbox_inches="tight"); plt.close()
    pd.DataFrame(cm).to_csv(os.path.join(save_dir,"confusion_matrix.csv"),index=False)

    if train_df is not None:
        #8 dataset dist
        c = (
                pd.concat([train_df["label"], val_df["label"]])
                .value_counts()
                .sort_index()
            )
        plt.figure(); c.plot(kind="bar"); plt.title("Dataset Distribution"); plt.savefig(os.path.join(figdir,"class_distribution.png"),dpi=300,bbox_inches="tight"); plt.close()
        #9 split
        plt.figure(); plt.bar(["Train","Validation"],[len(train_df),len(val_df)]); plt.savefig(os.path.join(figdir,"train_val_distribution.png"),dpi=300,bbox_inches="tight"); plt.close()
        #10 token length
        lens=[len(tokenizer.tokenize(t)) for t in train_df["text"]]
        plt.figure(); plt.hist(lens,bins=30); plt.title("Token Length"); plt.savefig(os.path.join(figdir,"token_length_histogram.png"),dpi=300,bbox_inches="tight"); plt.close()

    #11 prediction dist
    plt.figure(); pd.Series(pred_labels).value_counts().sort_index().plot(kind="bar"); plt.savefig(os.path.join(figdir,"prediction_distribution.png"),dpi=300,bbox_inches="tight"); plt.close()
    #12 true vs pred
    tv=pd.DataFrame({"True":pd.Series(true_labels).value_counts().sort_index(),
                     "Pred":pd.Series(pred_labels).value_counts().sort_index()})
    tv.plot(kind="bar"); plt.savefig(os.path.join(figdir,"true_vs_predict.png"),dpi=300,bbox_inches="tight"); plt.close()

    rep=classification_report(true_labels,pred_labels,target_names=["Law","Decree","Circular"],output_dict=True)
    pd.DataFrame(rep).T.to_csv(os.path.join(save_dir,"classification_report.csv"))
    classes=["Law","Decree","Circular"]
    #13 macro
    macro=[rep["macro avg"]["precision"],rep["macro avg"]["recall"],rep["macro avg"]["f1-score"]]
    plt.figure(); plt.bar(["Precision","Recall","F1"],macro); plt.savefig(os.path.join(figdir,"macro_metrics.png"),dpi=300,bbox_inches="tight"); plt.close()
    #14-17
    for metric,fname in [("precision","per_class_precision.png"),("recall","per_class_recall.png"),("f1-score","per_class_f1.png"),("support","support_bar.png")]:
        vals=[rep[c][metric] for c in classes]
        plt.figure(); plt.bar(classes,vals); plt.title(metric); plt.savefig(os.path.join(figdir,fname),dpi=300,bbox_inches="tight"); plt.close()
    #18 grouped metrics
    m=pd.DataFrame({m:[rep[c][m] for c in classes] for m in ["precision","recall","f1-score"]},index=classes)
    m.plot(kind="bar"); plt.savefig(os.path.join(figdir,"metrics_bar.png"),dpi=300,bbox_inches="tight"); plt.close()
    print("Saved figures to",figdir)
