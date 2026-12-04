"""Paso 14 MPRH: XGBoost en etiquetas simuladas, sin redividir los créditos.
Ejemplo: python entrenar_mprh_paso14_xgboost.py --input-dir bases_analiticas_mprh --output-dir resultados_xgboost_mprh
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, accuracy_score, brier_score_loss, confusion_matrix
from xgboost import XGBClassifier

TARGET='incumplimiento_6m'
EXCLUDE={'id_credito','conjunto',TARGET}
SPLITS=('entrenamiento','validacion','prueba')

def metrics(y,p,t):
    pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=int(len(y)),eventos=int(np.sum(y)),umbral=round(float(t),4),
      accuracy=round(accuracy_score(y,pred),5),precision=round(precision_score(y,pred,zero_division=0),5),
      recall=round(recall_score(y,pred,zero_division=0),5),f1=round(f1_score(y,pred,zero_division=0),5),
      roc_auc=round(roc_auc_score(y,p),5),pr_auc=round(average_precision_score(y,p),5),
      brier=round(brier_score_loss(y,p),5),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',default='bases_analiticas_mprh')
    parser.add_argument('--output-dir',default='resultados_xgboost_mprh')
    a=parser.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames={s:pd.read_csv(Path(a.input_dir)/f'base_entrenamiento_{s}.csv') for s in ('variable','persistente')}
    for s,df in frames.items():
        if df.id_credito.duplicated().any():raise ValueError(f'IDs duplicados en {s}')
        if not df[TARGET].isin([0,1]).all():raise ValueError(f'Etiquetas inválidas en {s}')
        if set(df.conjunto.unique())!=set(SPLITS):raise ValueError(f'División inválida en {s}')
    if set(zip(frames['variable'].id_credito,frames['variable'].conjunto))!=set(zip(frames['persistente'].id_credito,frames['persistente'].conjunto)):
        raise ValueError('Los créditos o conjuntos no coinciden entre escenarios')
    results=[]
    for scenario,df in frames.items():
        features=[c for c in df if c not in EXCLUDE]
        categorical=[c for c in features if df[c].dtype=='object']
        numeric=[c for c in features if c not in categorical]
        pre=ColumnTransformer([
          ('num',SimpleImputer(strategy='median'),numeric),
          ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                           ('onehot',OneHotEncoder(handle_unknown='ignore'))]),categorical)
        ])
        split={s:df[df.conjunto==s] for s in SPLITS}
        x={s:split[s][features] for s in SPLITS}
        y={s:split[s][TARGET].astype(int).to_numpy() for s in SPLITS}
        model=Pipeline([('preprocesamiento',pre),('modelo',XGBClassifier(
          n_estimators=250,max_depth=4,learning_rate=0.05,subsample=0.85,
          colsample_bytree=0.85,min_child_weight=8,reg_lambda=3,
          objective='binary:logistic',eval_metric='logloss',random_state=2026,n_jobs=4))])
        model.fit(x['entrenamiento'],y['entrenamiento'])
        pv=model.predict_proba(x['validacion'])[:,1]
        thresholds=np.arange(.10,.901,.025)
        threshold=float(max(thresholds,key=lambda t:f1_score(y['validacion'],pv>=t,zero_division=0)))
        pt=model.predict_proba(x['prueba'])[:,1]
        for s,p in [('validacion',pv),('prueba',pt)]:
            results.append(dict(escenario=scenario,modelo='xgboost',conjunto=s,**metrics(y[s],p,threshold)))
        pd.DataFrame({'id_credito':split['prueba'].id_credito.to_numpy(),
            'etiqueta_simulada':y['prueba'],'puntuacion_modelo':pt,
            'prediccion':(pt>=threshold).astype(int)}).to_csv(out/f'predicciones_{scenario}_xgboost.csv',index=False)
        print(f'{scenario}: umbral={threshold:.3f}, PR-AUC prueba={average_precision_score(y["prueba"],pt):.4f}')
    pd.DataFrame(results).to_csv(out/'metricas_xgboost.csv',index=False)
    (out/'nota_metodologica.json').write_text(json.dumps({
      'advertencia':'Las etiquetas son simuladas; estas métricas NO demuestran predicción real.',
      'hiperparametros':'Configuración fija exploratoria, sin optimización en prueba.',
      'umbral':'Seleccionado por F1 en validación.',
      'division':'Se respeta conjunto de cada base; no se vuelve a dividir.',
      'preprocesamiento':'Ajustado exclusivamente con entrenamiento.',
      'semilla':2026},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Guardado en:',out.resolve())
if __name__=='__main__':main()
