"""Paso 12 del MPRH: evaluación experimental sobre etiquetas simuladas.
Uso: python entrenar_mprh_paso12.py --input-dir RUTA --output-dir RUTA
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                             precision_score, recall_score, accuracy_score,
                             brier_score_loss, confusion_matrix)

TARGET='incumplimiento_6m'
EXCLUDE={'id_credito','conjunto',TARGET}
SPLITS=('entrenamiento','validacion','prueba')

def metrics(y, p, threshold):
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=int(len(y)), eventos=int(np.sum(y)), umbral=round(float(threshold),4),
        accuracy=round(accuracy_score(y,pred),5), precision=round(precision_score(y,pred,zero_division=0),5),
        recall=round(recall_score(y,pred,zero_division=0),5), f1=round(f1_score(y,pred,zero_division=0),5),
        roc_auc=round(roc_auc_score(y,p),5), pr_auc=round(average_precision_score(y,p),5),
        brier=round(brier_score_loss(y,p),5), tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input-dir',default='.')
    ap.add_argument('--output-dir',default='resultados_modelos_mprh')
    args=ap.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames={s:pd.read_csv(Path(args.input_dir)/f'base_entrenamiento_{s}.csv') for s in ('variable','persistente')}
    if frames['variable'].id_credito.duplicated().any() or frames['persistente'].id_credito.duplicated().any():
        raise ValueError('Hay IDs duplicados')
    ids={s:set(zip(df.id_credito,df.conjunto)) for s,df in frames.items()}
    if ids['variable']!=ids['persistente']: raise ValueError('Los escenarios no tienen idénticos créditos y conjuntos')
    results=[]
    for scenario,df in frames.items():
        if not set(df.conjunto.unique())==set(SPLITS):raise ValueError('División de conjuntos incorrecta')
        if not df[TARGET].isin([0,1]).all():raise ValueError('Etiquetas no binarias')
        features=[c for c in df.columns if c not in EXCLUDE]
        cat=[c for c in features if df[c].dtype=='object']
        num=[c for c in features if c not in cat]
        pre=ColumnTransformer([
            ('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
            ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                             ('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
        split={s:df[df.conjunto==s] for s in SPLITS}
        X={s:split[s][features] for s in SPLITS}; y={s:split[s][TARGET].astype(int).to_numpy() for s in SPLITS}
        algorithms={
          'regresion_logistica':LogisticRegression(max_iter=1200,random_state=2026),
          'random_forest':RandomForestClassifier(n_estimators=120,max_depth=12,min_samples_leaf=15,
                                                random_state=2026,n_jobs=-1)
        }
        for name,est in algorithms.items():
            model=Pipeline([('preprocesamiento',pre),('modelo',est)])
            model.fit(X['entrenamiento'],y['entrenamiento'])
            p_val=model.predict_proba(X['validacion'])[:,1]
            thresholds=np.arange(.10,.901,.025)
            threshold=float(max(thresholds,key=lambda t:f1_score(y['validacion'],p_val>=t,zero_division=0)))
            val=metrics(y['validacion'],p_val,threshold)
            p_test=model.predict_proba(X['prueba'])[:,1]
            test=metrics(y['prueba'],p_test,threshold)
            results.append(dict(escenario=scenario,modelo=name,conjunto='validacion',**val))
            results.append(dict(escenario=scenario,modelo=name,conjunto='prueba',**test))
            pd.DataFrame({'id_credito':split['prueba'].id_credito,'etiqueta_simulada':y['prueba'],
                          'puntuacion_modelo':p_test,'prediccion':(p_test>=threshold).astype(int)}).to_csv(
                              out/f'predicciones_{scenario}_{name}.csv',index=False)
            print(f'{scenario} | {name} | PR-AUC prueba: {test["pr_auc"]:.4f} | Recall: {test["recall"]:.4f} | F1: {test["f1"]:.4f}')
    pd.DataFrame(results).to_csv(out/'metricas_modelos.csv',index=False)
    (out/'nota_metodologica.json').write_text(json.dumps({
        'advertencia':'Etiquetas simuladas; las métricas NO demuestran predicción de incumplimiento real.',
        'division':'La división se recibe de las bases analíticas, sin redividir.',
        'umbral':'Seleccionado por F1 exclusivamente en validación; prueba permanece intacta.',
        'preprocesamiento':'Imputación, escalado y codificación ajustados exclusivamente con entrenamiento.',
        'modelos':'Parámetros de primera línea base, sin búsqueda de hiperparámetros.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Archivos guardados en:',out.resolve())

if __name__=='__main__':main()
