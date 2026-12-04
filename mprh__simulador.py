#!/usr/bin/env python3
"""
Motor experimental de simulación del MPRH (Modelo de Predicción de Riesgo Hipotecario).

IMPORTANTE:
- Los parámetros incluidos son SUPUESTOS EXPERIMENTALES ilustrativos, no tasas observadas.
- El resultado representa un escenario simulado; no es una predicción validada para una cartera real.
- La columna original `incumplimiento` se usa solo para excluir créditos ya etiquetados como
  incumplidos en la fecha de referencia. Nunca se usa como predictor ni para construir la etiqueta futura.
- `meses_atraso * 30` es una aproximación a días; debe documentarse como tal.
- La simulación no estima efectos causales de la reestructuración.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# CONFIGURACIÓN EXPERIMENTAL
# Todos los valores de esta sección son supuestos ilustrativos, no datos
# estimados empíricamente. Deben ajustarse/documentarse antes del informe.
# ---------------------------------------------------------------------
CONFIG: dict[str, Any] = {
    "horizonte_meses": 6,
    "umbral_incumplimiento_dias": 90,
    "semilla_aleatoria": 2026,

    # Ponderaciones del índice de presión financiera (suman 1).
    # Son pesos de diseño, no coeficientes estimados.
    "pesos_indice": {
        "atraso": 0.45,
        "carga_pago": 0.35,
        "presion_ingreso": 0.20,
    },

    # Probabilidades mensuales ilustrativas para transición desde estado
    # no incumplido. El código las modifica según el índice de presión.
    "escenarios": {
        "variable": {
            "prob_empeorar_base": 0.10,
            "prob_mejorar_base": 0.18,
        },
        "persistente": {
            "prob_empeorar_base": 0.16,
            "prob_mejorar_base": 0.06,
        },
    },

    # Sensibilidad del parámetro de reestructuración.
    # 0.0 = sin efecto supuesto; 0.10 = reducción hipotética de 10 puntos
    # porcentuales en la probabilidad calculada de empeorar, antes de límites.
    # No representa una eficacia real observada.
    "efecto_reestructuracion": 0.0,

    # Límites técnicos para evitar probabilidades imposibles.
    "prob_empeorar_min": 0.01,
    "prob_empeorar_max": 0.70,
    "prob_mejorar_min": 0.01,
    "prob_mejorar_max": 0.70,
}


FEATURES_CANDIDATAS = [
    "edad",
    "antiguedad_laboral_meses",
    "ingreso_mensual_mxn",
    "relacion_sm_uma",
    "monto_original_credito_mxn",
    "saldo_actual_uma",
    "saldo_actual_mxn",
    "pago_mensual_mxn",
    "carga_pago_pct",
    "meses_atraso",
    "plazo_original_años",
    "tasa_interes_anual",
    "antiguedad_credito_meses",
    "meses_restantes_para_vencer",
    "alcaldia",
    "institucion",
    "tipo_acreditado",
    "grupo_vulnerabilidad",
]


def validar_config(config: dict[str, Any]) -> None:
    """Valida parámetros básicos y consistencia de las probabilidades."""
    if config["horizonte_meses"] < 1:
        raise ValueError("horizonte_meses debe ser mayor que cero.")
    if config["umbral_incumplimiento_dias"] <= 0:
        raise ValueError("umbral_incumplimiento_dias debe ser mayor que cero.")

    pesos = config["pesos_indice"]
    if not np.isclose(sum(pesos.values()), 1.0):
        raise ValueError("Los pesos de indice deben sumar 1.")

    for nombre, esc in config["escenarios"].items():
        p_empeorar = esc["prob_empeorar_base"]
        p_mejorar = esc["prob_mejorar_base"]
        if not (0 <= p_empeorar <= 1 and 0 <= p_mejorar <= 1):
            raise ValueError(f"Probabilidades fuera de rango en escenario {nombre}.")
        if p_empeorar + p_mejorar > 1:
            raise ValueError(
                f"En escenario {nombre}, prob_empeorar_base + "
                "prob_mejorar_base no puede superar 1."
            )


def normalizar_0_1(serie: pd.Series, invertir: bool = False) -> pd.Series:
    """Normalización robusta por percentiles; no modifica el archivo original."""
    x = pd.to_numeric(serie, errors="coerce")
    p05, p95 = x.quantile([0.05, 0.95])
    if pd.isna(p05) or pd.isna(p95) or p95 <= p05:
        resultado = pd.Series(0.5, index=serie.index, dtype=float)
    else:
        resultado = ((x.clip(p05, p95) - p05) / (p95 - p05)).astype(float)
    resultado = resultado.fillna(0.5).clip(0, 1)
    return 1 - resultado if invertir else resultado


def preparar_datos(df: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepara la cohorte elegible y registra exclusiones."""
    requeridas = {"id_credito", "meses_atraso"}
    faltantes = requeridas - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {sorted(faltantes)}")

    trabajo = df.copy()
    trabajo["meses_atraso"] = pd.to_numeric(trabajo["meses_atraso"], errors="coerce")
    trabajo["dias_atraso_inicial_aprox"] = trabajo["meses_atraso"].fillna(0).clip(lower=0) * 30

    motivos = pd.Series("", index=trabajo.index, dtype="object")
    motivos.loc[trabajo["meses_atraso"].isna()] = "meses_atraso ausente/no numérico"

    if "incumplimiento" in trabajo.columns:
        inc = pd.to_numeric(trabajo["incumplimiento"], errors="coerce")
        motivos.loc[(motivos == "") & (inc == 1)] = "ya etiquetado como incumplido en fecha inicial"
    else:
        inc = pd.Series(0, index=trabajo.index)

    umbral = config["umbral_incumplimiento_dias"]
    motivos.loc[
        (motivos == "") & (trabajo["dias_atraso_inicial_aprox"] >= umbral)
    ] = "ya alcanza el umbral experimental al inicio"

    if "estatus_credito" in trabajo.columns:
        liquidado = trabajo["estatus_credito"].astype(str).str.strip().str.lower().eq("liquidado")
        motivos.loc[(motivos == "") & liquidado] = "crédito liquidado en fecha inicial"

    trabajo["motivo_exclusion"] = motivos
    excluidos = trabajo.loc[trabajo["motivo_exclusion"] != ""].copy()
    elegibles = trabajo.loc[trabajo["motivo_exclusion"] == ""].copy()

    if elegibles.empty:
        raise ValueError(
            "No quedaron créditos elegibles. Revise la definición de cohorte inicial "
            "y la calidad de los campos."
        )

    # Construir un índice de presión solo para guiar la simulación.
    # No se presenta como probabilidad de incumplimiento real.
    carga = (
        pd.to_numeric(elegibles["carga_pago_pct"], errors="coerce")
        if "carga_pago_pct" in elegibles else pd.Series(np.nan, index=elegibles.index)
    )
    ingreso = (
        pd.to_numeric(elegibles["ingreso_mensual_mxn"], errors="coerce")
        if "ingreso_mensual_mxn" in elegibles else pd.Series(np.nan, index=elegibles.index)
    )
    atraso = elegibles["dias_atraso_inicial_aprox"]

    atraso_norm = (atraso / umbral).clip(0, 1)
    carga_norm = normalizar_0_1(carga)
    ingreso_presion = normalizar_0_1(ingreso, invertir=True)

    pesos = config["pesos_indice"]
    elegibles["indice_presion_simulado"] = (
        pesos["atraso"] * atraso_norm
        + pesos["carga_pago"] * carga_norm
        + pesos["presion_ingreso"] * ingreso_presion
    ).clip(0, 1)

    return elegibles, excluidos


def simular_escenario(
    elegibles: pd.DataFrame,
    config: dict[str, Any],
    escenario: str,
    reestructuracion: bool = False,
    semilla_extra: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simula trayectorias mensuales.
    Devuelve:
      - detalle mensual: una fila por crédito y mes
      - etiquetas: una fila por crédito, con incumplimiento_6m
    """
    if escenario not in config["escenarios"]:
        raise ValueError(f"Escenario desconocido: {escenario}")

    rng = np.random.default_rng(config["semilla_aleatoria"] + semilla_extra)
    p_base = config["escenarios"][escenario]["prob_empeorar_base"]
    p_mejora_base = config["escenarios"][escenario]["prob_mejorar_base"]
    umbral = config["umbral_incumplimiento_dias"]
    horizonte = config["horizonte_meses"]

    filas_mensuales = []
    filas_etiquetas = []

    for _, credito in elegibles.iterrows():
        credito_id = credito["id_credito"]
        dias = float(credito["dias_atraso_inicial_aprox"])
        indice = float(credito["indice_presion_simulado"])
        evento_ocurrido = False
        mes_evento = np.nan

        for mes in range(1, horizonte + 1):
            if evento_ocurrido:
                accion = "incumplimiento_previo_en_horizonte"
            else:
                # El índice de presión modula la probabilidad de empeorar.
                # Coeficientes de modulación = supuestos de diseño.
                p_empeorar = p_base + 0.25 * indice

                if reestructuracion:
                    p_empeorar -= float(config["efecto_reestructuracion"])

                p_empeorar = float(np.clip(
                    p_empeorar,
                    config["prob_empeorar_min"],
                    config["prob_empeorar_max"],
                ))

                # A mayor presión, menor probabilidad de mejora.
                p_mejorar = p_mejora_base * (1 - 0.65 * indice)
                p_mejorar = float(np.clip(
                    p_mejorar,
                    config["prob_mejorar_min"],
                    config["prob_mejorar_max"],
                ))

                # Mantenerse es la probabilidad residual.
                if p_empeorar + p_mejorar > 1:
                    total = p_empeorar + p_mejorar
                    p_empeorar /= total
                    p_mejorar /= total
                p_mantener = 1 - p_empeorar - p_mejorar

                u = rng.random()
                if u < p_empeorar:
                    accion = "empeora"
                    dias += 30
                elif u < p_empeorar + p_mantener:
                    accion = "se_mantiene"
                else:
                    accion = "mejora"
                    dias = max(0, dias - 30)

                if dias >= umbral:
                    evento_ocurrido = True
                    mes_evento = mes

            filas_mensuales.append({
                "id_credito": credito_id,
                "mes_simulado": mes,
                "escenario": escenario,
                "reestructuracion_simulada": int(reestructuracion),
                "dias_atraso_simulados": int(round(dias)),
                "accion_simulada": accion,
                "evento_incumplimiento_mes": int(evento_ocurrido and mes_evento == mes),
                "indice_presion_simulado": indice,
            })

        filas_etiquetas.append({
            "id_credito": credito_id,
            "escenario": escenario,
            "reestructuracion_simulada": int(reestructuracion),
            "incumplimiento_6m": int(evento_ocurrido),
            "mes_evento_incumplimiento": mes_evento,
            "dias_atraso_inicial_aprox": int(round(credito["dias_atraso_inicial_aprox"])),
            "indice_presion_simulado": indice,
            "semilla_aleatoria": config["semilla_aleatoria"] + semilla_extra,
        })

    return pd.DataFrame(filas_mensuales), pd.DataFrame(filas_etiquetas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Motor experimental de simulación MPRH.")
    parser.add_argument("--input", required=True, help="Ruta al archivo Excel de entrada.")
    parser.add_argument("--output-dir", default="salida_mprh", help="Carpeta para resultados.")
    parser.add_argument(
        "--escenario",
        choices=["variable", "persistente", "ambos"],
        default="ambos",
        help="Escenario de evolución que se ejecutará.",
    )
    parser.add_argument(
        "--reestructuracion",
        action="store_true",
        help="Ejecuta también el escenario hipotético con reestructuración.",
    )
    parser.add_argument(
        "--efecto-reestructuracion",
        type=float,
        default=0.0,
        help="Reducción hipotética de la probabilidad de empeorar. Ejemplo 0.05. No es efecto observado.",
    )
    args = parser.parse_args()

    config = json.loads(json.dumps(CONFIG))
    config["efecto_reestructuracion"] = args.efecto_reestructuracion
    validar_config(config)

    entrada = Path(args.input)
    salida = Path(args.output_dir)
    salida.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(entrada, sheet_name="creditos")
    elegibles, excluidos = preparar_datos(df, config)

    if not excluidos.empty:
        excluidos.to_csv(salida / "creditos_excluidos.csv", index=False)

    escenarios = ["variable", "persistente"] if args.escenario == "ambos" else [args.escenario]
    resumenes = []

    for i, nombre in enumerate(escenarios):
        mensual, etiquetas = simular_escenario(
            elegibles, config, nombre, reestructuracion=False, semilla_extra=i
        )
        mensual.to_csv(salida / f"trayectoria_{nombre}_sin_reestructura.csv", index=False)
        etiquetas.to_csv(salida / f"etiquetas_{nombre}_sin_reestructura.csv", index=False)
        resumenes.append(etiquetas.assign(escenario_nombre=nombre, intervencion="sin_reestructura"))

        if args.reestructuracion:
            mensual_r, etiquetas_r = simular_escenario(
                elegibles, config, nombre, reestructuracion=True, semilla_extra=i
            )
            mensual_r.to_csv(salida / f"trayectoria_{nombre}_con_reestructura.csv", index=False)
            etiquetas_r.to_csv(salida / f"etiquetas_{nombre}_con_reestructura.csv", index=False)
            resumenes.append(etiquetas_r.assign(escenario_nombre=nombre, intervencion="con_reestructura"))

    resumen = pd.concat(resumenes, ignore_index=True)
    resumen.to_csv(salida / "resumen_etiquetas_mprh.csv", index=False)

    config["archivo_entrada"] = str(entrada)
    config["hoja_entrada"] = "creditos"
    config["nota"] = (
        "Resultados simulados bajo supuestos configurables; no representan tasas observadas "
        "ni validación de desempeño en cartera real."
    )
    (salida / "configuracion_experimento.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    reporte = {
        "registros_originales": int(len(df)),
        "creditos_elegibles": int(len(elegibles)),
        "creditos_excluidos": int(len(excluidos)),
        "escenarios_ejecutados": escenarios,
        "reestructuracion_ejecutada": bool(args.reestructuracion),
        "parametros_experimentales": config,
        "advertencia": (
            "Las etiquetas son simuladas. No utilizar estas métricas como desempeño real "
            "ni como probabilidad real de incumplimiento."
        ),
    }
    (salida / "reporte_ejecucion.json").write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Simulación terminada.")
    print(f"Registros originales: {len(df):,}")
    print(f"Créditos elegibles: {len(elegibles):,}")
    print(f"Créditos excluidos: {len(excluidos):,}")
    print(f"Archivos guardados en: {salida.resolve()}")
    print("IMPORTANTE: las etiquetas generadas son simuladas, no resultados observados.")


if __name__ == "__main__":
    main()
