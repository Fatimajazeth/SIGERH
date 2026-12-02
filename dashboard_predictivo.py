import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


def historico_sintetico(cartera):
    # Panel agregado de cohortes fijas, no reconstrucción de pagos reales.
    fechas = pd.to_datetime(cartera['fecha_corte'], dayfirst=True, errors='coerce').dropna()
    fin = fechas.max().to_period('M').to_timestamp()
    fechas = pd.date_range(end=fin, periods=36, freq='MS')
    rng = np.random.default_rng(42)
    t = np.arange(36)
    mora = cartera['meses_atraso'].gt(0).mean()*100
    riesgo = cartera['probabilidad_incumplimiento'].mean()*100
    saldo = cartera['saldo_actual_mxn'].mean()
    def serie(base, amplitud, tendencia, limite):
        v = base + amplitud*np.sin(t*2*np.pi/12) + tendencia*(t-35) + rng.normal(0, amplitud/4,36)
        v += base-v[-1]
        return np.clip(v,0,limite)
    return pd.DataFrame({'fecha':fechas,'Créditos con atraso (%)':serie(mora,1.2,.06,100),'Puntuación media de incumplimiento (%)':serie(riesgo,0.8,.04,100),'Saldo medio (MXN)':serie(saldo,saldo*.012,saldo*.002,np.inf)})


def pronosticar(y, horizonte, limite):
    y=np.asarray(y,dtype=float); x=np.arange(len(y)); errores=[[],[]]
    for k in range(18,len(y)):
        errores[0].append(abs(y[k]-y[k-1]))
        errores[1].append(abs(y[k]-np.polyval(np.polyfit(x[:k],y[:k],1),k)))
    mae=np.mean(errores,axis=1); modelo=int(np.argmin(mae))
    futuro=np.arange(len(y),len(y)+horizonte)
    pred=np.repeat(y[-1],horizonte) if modelo==0 else np.polyval(np.polyfit(x,y,1),futuro)
    return np.clip(pred,0,limite),float(mae[modelo]),['Último valor','Tendencia lineal'][modelo]


def dashboard_predictivo(d, escenario, conjunto, preparar_figura, cartera):
    st.subheader('Dashboard predictivo y proyección hipotecaria')
    st.info('Prototipo académico: datos sintéticos y escenarios experimentales. No representa una cartera real.')
    modo=st.radio('Modalidad',['Pronóstico mensual simulado','Escenarios MPRH'],horizontal=True)
    if modo=='Escenarios MPRH':
        st.caption(f'{escenario} · {conjunto} · filtros laterales aplicados')
        if d.empty:
            st.info('No hay registros para los filtros seleccionados.'); return
        tasa=d.etiqueta_simulada.mean(); meses=np.arange(7); curva=1-(1-tasa)**(meses/6); curva[0]=0
        st.metric('Frecuencia de eventos simulados a seis meses',f'{tasa:.2%}')
        fig=go.Figure(go.Scatter(x=meses,y=curva*100,mode='lines+markers',line=dict(color='#760E30',dash='dash')))
        preparar_figura(fig); fig.update_layout(xaxis_title='Mes',yaxis_title='Frecuencia acumulada (%)'); st.plotly_chart(fig,use_container_width=True)
        st.caption('Interpolación ilustrativa con tasa constante; no modifica ni amplía el horizonte del MPRH.')
        return
    st.caption('Histórico artificial de 36 meses, anclado a los promedios de la base completa. No son observaciones mensuales de los mismos créditos. Los filtros MPRH no se aplican.')
    h=historico_sintetico(cartera)
    indicador=st.selectbox('Indicador',list(h.columns[1:]))
    horizonte=st.select_slider('Horizonte (meses)',options=[3,6,12],value=6)
    y=h[indicador].to_numpy(); limite=100 if '(%)' in indicador else np.inf
    pred,mae,modelo=pronosticar(y,horizonte,limite)
    fechas=pd.date_range(h.fecha.iloc[-1]+pd.offsets.MonthBegin(1),periods=horizonte,freq='MS')
    a,b,c=st.columns(3); a.metric('Último valor simulado',f'{y[-1]:,.2f}'); b.metric('Proyección final',f'{pred[-1]:,.2f}'); c.metric('Error medio a un mes',f'{mae:,.2f}')
    fig=go.Figure(); fig.add_trace(go.Scatter(x=h.fecha,y=y,name='Histórico sintético',mode='lines+markers',line=dict(color='#43805D'))); fig.add_trace(go.Scatter(x=[h.fecha.iloc[-1],*fechas],y=[y[-1],*pred],name='Pronóstico experimental',mode='lines+markers',line=dict(color='#760E30',dash='dash')))
    preparar_figura(fig); fig.update_layout(xaxis_title='Mes',yaxis_title=indicador); st.plotly_chart(fig,use_container_width=True)
    st.caption(f'Modelo: {modelo}. Selección por error absoluto medio en validación cronológica a un paso sobre la serie artificial. No mide precisión real ni incluye intervalos de incertidumbre.')
    tabla=pd.DataFrame({'fecha':fechas,'pronostico':pred}); st.dataframe(tabla,hide_index=True,use_container_width=True)
    st.download_button('Descargar pronóstico',tabla.to_csv(index=False).encode('utf-8-sig'),'SIGERH_pronostico.csv','text/csv')
    st.download_button('Descargar histórico sintético',h.to_csv(index=False).encode('utf-8-sig'),'historico_simulado.csv','text/csv')
