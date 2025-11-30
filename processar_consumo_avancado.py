"""
Script Avançado de Processamento de Consumo de Combustível e Risco de Cracas
Inclui variáveis oceanográficas (beaufortScale e temperatura_agua)
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LEITURA DOS DADOS
# ============================================================================
print("=" * 80)
print("PROCESSAMENTO AVANÇADO DE CONSUMO E RISCO DE CRACAS")
print("=" * 80)
print("\n1. Lendo arquivo CSV...")

df = pd.read_csv('ResultadoQueryEventos_Completo.csv')
print(f"   ✓ Dados carregados: {len(df)} registros")
print(f"   ✓ Colunas originais: {len(df.columns)}")

# ============================================================================
# 2. CRIAÇÃO DA COLUNA TRIM (SE NÃO EXISTIR)
# ============================================================================
print("\n2. Verificando/criando coluna 'trim'...")

if 'trim' not in df.columns:
    df['trim'] = df['aftDraft'] - df['fwdDraft']
    print(f"   ✓ Coluna 'trim' criada")
else:
    # Recalcular trim para garantir consistência
    df['trim'] = df['aftDraft'] - df['fwdDraft']
    print(f"   ✓ Coluna 'trim' recalculada")

# ============================================================================
# 3. ANÁLISE DE VARIÁVEIS DISPONÍVEIS
# ============================================================================
print("\n3. Analisando variáveis disponíveis...")

# Variáveis base (sempre usadas)
variaveis_base = ['speedGps', 'trim', 'distance', 'duration', 'beaufortScale']

# Variáveis opcionais
variaveis_opcionais = ['temperatura_agua', 'seaCondition']

print("\n   📊 Diagnóstico de valores válidos:")
variaveis_modelo_base = []
variaveis_modelo_completo = []

# Verificar variáveis base
for var in variaveis_base:
    if var in df.columns:
        nulos = df[var].isna().sum()
        validos = len(df) - nulos
        percentual_valido = (validos / len(df)) * 100
        print(f"      {var:25s}: {validos:6d} válidos ({percentual_valido:5.1f}%)")
        
        if percentual_valido >= 10.0:
            variaveis_modelo_base.append(var)
            variaveis_modelo_completo.append(var)
    else:
        print(f"      {var:25s}: coluna não encontrada")

# Verificar variáveis opcionais
tem_temperatura = False
for var in variaveis_opcionais:
    if var in df.columns:
        nulos = df[var].isna().sum()
        validos = len(df) - nulos
        percentual_valido = (validos / len(df)) * 100
        print(f"      {var:25s}: {validos:6d} válidos ({percentual_valido:5.1f}%) [OPCIONAL]")
        
        if percentual_valido >= 10.0:
            variaveis_modelo_completo.append(var)
            if var == 'temperatura_agua':
                tem_temperatura = True
    else:
        print(f"      {var:25s}: coluna não encontrada")

print(f"\n   ✓ Variáveis base (sempre usadas): {variaveis_modelo_base}")
if tem_temperatura:
    print(f"   ✓ Modelo completo (com temperatura): {variaveis_modelo_completo}")
    print(f"   ℹ Serão treinados 2 modelos: um com e outro sem temperatura_agua")

# ============================================================================
# 4. PREPARAÇÃO E TREINAMENTO DOS MODELOS
# ============================================================================
print("\n4. Preparando e treinando modelos de regressão linear...")

# Treinar modelo base (sem temperatura)
print("\n   📊 Modelo BASE (sem temperatura_agua):")
colunas_treino_base = ['CONSUMED_QUANTITY'] + variaveis_modelo_base
mask_validos_base = df[colunas_treino_base].notna().all(axis=1)
df_treino_base = df[mask_validos_base].copy()

print(f"      Registros válidos: {len(df_treino_base)} de {len(df)} ({len(df_treino_base)/len(df)*100:.1f}%)")

if len(df_treino_base) < 10:
    print("\n   ⚠ ERRO: Dados insuficientes para treinar o modelo base!")
    exit(1)

X_treino_base = df_treino_base[variaveis_modelo_base]
y_treino_base = df_treino_base['CONSUMED_QUANTITY']

model_base = LinearRegression()
model_base.fit(X_treino_base, y_treino_base)
r2_base = model_base.score(X_treino_base, y_treino_base)
print(f"      ✓ Modelo base treinado - R²: {r2_base:.4f}")

# Treinar modelo completo (com temperatura) se disponível
model_completo = None
r2_completo = None
df_treino_completo = None

if tem_temperatura:
    print("\n   📊 Modelo COMPLETO (com temperatura_agua):")
    colunas_treino_completo = ['CONSUMED_QUANTITY'] + variaveis_modelo_completo
    mask_validos_completo = df[colunas_treino_completo].notna().all(axis=1)
    df_treino_completo = df[mask_validos_completo].copy()
    
    print(f"      Registros válidos: {len(df_treino_completo)} de {len(df)} ({len(df_treino_completo)/len(df)*100:.1f}%)")
    
    if len(df_treino_completo) >= 10:
        X_treino_completo = df_treino_completo[variaveis_modelo_completo]
        y_treino_completo = df_treino_completo['CONSUMED_QUANTITY']
        
        model_completo = LinearRegression()
        model_completo.fit(X_treino_completo, y_treino_completo)
        r2_completo = model_completo.score(X_treino_completo, y_treino_completo)
        print(f"      ✓ Modelo completo treinado - R²: {r2_completo:.4f}")
    else:
        print(f"      ⚠ Poucos dados para modelo completo, usando apenas modelo base")
        tem_temperatura = False

# ============================================================================
# 5. GERAÇÃO DE PREVISÕES PARA TODO O DATASET
# ============================================================================
print("\n5. Gerando previsões de consumo esperado...")

# Inicializar/resetar colunas calculadas
df['consumo_esperado'] = np.nan
df['desvio'] = np.nan
df['risco_cracas_percentual'] = np.nan

# Estratégia: usar modelo completo quando temperatura está disponível, senão usar modelo base
if tem_temperatura:
    # Previsões com modelo completo (quando temperatura está disponível)
    mask_completo = df[variaveis_modelo_completo].notna().all(axis=1)
    if mask_completo.sum() > 0:
        X_completo = df.loc[mask_completo, variaveis_modelo_completo]
        previsoes_completo = model_completo.predict(X_completo)
        # Correção 1: garantir que consumo_esperado seja no mínimo 0.01
        df.loc[mask_completo, 'consumo_esperado'] = np.maximum(previsoes_completo, 0.01)
        print(f"   ✓ Previsões com modelo COMPLETO: {mask_completo.sum()} registros")
    
    # Previsões com modelo base (quando temperatura NÃO está disponível)
    mask_base = df[variaveis_modelo_base].notna().all(axis=1) & ~mask_completo
    if mask_base.sum() > 0:
        X_base = df.loc[mask_base, variaveis_modelo_base]
        previsoes_base = model_base.predict(X_base)
        # Correção 1: garantir que consumo_esperado seja no mínimo 0.01
        df.loc[mask_base, 'consumo_esperado'] = np.maximum(previsoes_base, 0.01)
        print(f"   ✓ Previsões com modelo BASE: {mask_base.sum()} registros")
    
    total_previsoes = mask_completo.sum() + mask_base.sum()
    print(f"   ✓ Total de previsões: {total_previsoes} registros")
else:
    # Apenas modelo base disponível
    mask_base = df[variaveis_modelo_base].notna().all(axis=1)
    if mask_base.sum() > 0:
        X_base = df.loc[mask_base, variaveis_modelo_base]
        previsoes_base = model_base.predict(X_base)
        # Correção 1: garantir que consumo_esperado seja no mínimo 0.01
        df.loc[mask_base, 'consumo_esperado'] = np.maximum(previsoes_base, 0.01)
        print(f"   ✓ Previsões geradas: {mask_base.sum()} registros")

# ============================================================================
# 6. CÁLCULO DO DESVIO
# ============================================================================
print("\n6. Calculando desvios...")

# Calcular desvio apenas onde há CONSUMED_QUANTITY e consumo_esperado
mask_desvio = df['CONSUMED_QUANTITY'].notna() & df['consumo_esperado'].notna()

# Correção 2: desvio negativo tratado como zero (não há risco se consumo real < esperado)
desvio_bruto = df.loc[mask_desvio, 'CONSUMED_QUANTITY'] - df.loc[mask_desvio, 'consumo_esperado']
df.loc[mask_desvio, 'desvio'] = np.maximum(desvio_bruto, 0)

if mask_desvio.sum() > 0:
    print(f"   ✓ Desvios calculados para {mask_desvio.sum()} registros")
    print(f"   ✓ Desvio médio: {df.loc[mask_desvio, 'desvio'].mean():.2f}")
    print(f"   ✓ Desvio std: {df.loc[mask_desvio, 'desvio'].std():.2f}")
    desvios_positivos = (df.loc[mask_desvio, 'desvio'] > 0).sum()
    print(f"   ✓ Registros com desvio positivo: {desvios_positivos} ({desvios_positivos/mask_desvio.sum()*100:.1f}%)")
else:
    print(f"   ⚠ Nenhum desvio calculado")

# ============================================================================
# 7. CÁLCULO DO RISCO DE CRACAS PERCENTUAL
# ============================================================================
print("\n7. Calculando risco de cracas percentual...")

# Correções 3 e 4: cálculo seguro do risco, evitando explosões e divisão por zero
mask_risco = df['desvio'].notna() & df['consumo_esperado'].notna()

# Inicializar risco como 0
df.loc[mask_risco, 'risco_cracas_percentual'] = 0.0

# Calcular risco apenas onde consumo_esperado >= 0.01 (evitar divisão por zero)
mask_calculo = mask_risco & (df['consumo_esperado'] >= 0.01)

if mask_calculo.sum() > 0:
    # Correção 3: fórmula segura limitada a 100%
    risco_calculado = (df.loc[mask_calculo, 'desvio'] / df.loc[mask_calculo, 'consumo_esperado']) * 100
    df.loc[mask_calculo, 'risco_cracas_percentual'] = np.minimum(risco_calculado, 100.0)

registros_com_risco = df['risco_cracas_percentual'].notna().sum()
if registros_com_risco > 0:
    print(f"   ✓ Risco calculado para {registros_com_risco} registros")
    print(f"   ✓ Risco médio: {df['risco_cracas_percentual'].mean():.2f}%")
    riscos_acima_zero = (df['risco_cracas_percentual'] > 0).sum()
    print(f"   ✓ Registros com risco > 0%: {riscos_acima_zero} ({riscos_acima_zero/registros_com_risco*100:.1f}%)")
else:
    print(f"   ⚠ Nenhum risco calculado")

# Converter risco de percentual (0-100) para decimal (0-1)
df['risco_cracas_percentual'] = df['risco_cracas_percentual'] / 100

# ============================================================================
# 8. IDENTIFICAR ÚLTIMA ATUALIZAÇÃO POR NAVIO (COM RISCO VÁLIDO)
# ============================================================================
print("\n8. Identificando última atualização por navio (com risco de cracas válido)...")

# Converter datas para datetime se necessário
if 'endGMTDate' in df.columns:
    df['endGMTDate'] = pd.to_datetime(df['endGMTDate'], errors='coerce')
    coluna_data = 'endGMTDate'
else:
    print("   ⚠ Coluna 'endGMTDate' não encontrada, usando 'startGMTDate'")
    df['startGMTDate'] = pd.to_datetime(df['startGMTDate'], errors='coerce')
    coluna_data = 'startGMTDate'

# Inicializar coluna
df['is_ultima_atualizacao'] = False

# Filtrar apenas registros com risco válido (não nulo e > 0)
df_com_risco = df[(df['risco_cracas_percentual'].notna()) & (df['risco_cracas_percentual'] > 0)].copy()

if len(df_com_risco) > 0:
    # Para cada navio, encontrar a data mais recente COM risco válido
    for navio in df['shipName'].unique():
        df_navio_com_risco = df_com_risco[df_com_risco['shipName'] == navio]
        
        if len(df_navio_com_risco) > 0:
            # Encontrar a data mais recente deste navio com risco válido
            ultima_data_com_risco = df_navio_com_risco[coluna_data].max()
            
            # Marcar o(s) registro(s) com essa data como última atualização
            mask_ultima = (df['shipName'] == navio) & (df[coluna_data] == ultima_data_com_risco) & (df['risco_cracas_percentual'] > 0)
            df.loc[mask_ultima, 'is_ultima_atualizacao'] = True
    
    navios_unicos = df['shipName'].nunique()
    navios_com_risco = df_com_risco['shipName'].nunique()
    ultimas_atualizacoes = df['is_ultima_atualizacao'].sum()
    print(f"   ✓ Navios únicos no dataset: {navios_unicos}")
    print(f"   ✓ Navios com risco válido: {navios_com_risco}")
    print(f"   ✓ Últimas atualizações marcadas (com risco > 0): {ultimas_atualizacoes}")
else:
    print(f"   ⚠ Nenhum registro com risco válido encontrado")
    navios_unicos = df['shipName'].nunique()
    print(f"   ✓ Navios únicos no dataset: {navios_unicos}")

# ============================================================================
# 9. SALVAMENTO DO ARQUIVO (SOBRESCREVENDO O ORIGINAL)
# ============================================================================
print("\n9. Salvando arquivo processado...")

df.to_csv('ResultadoQueryEventos_Completo.csv', index=False)
print(f"   ✓ Arquivo 'ResultadoQueryEventos_Completo.csv' atualizado com sucesso!")
print(f"   ✓ Total de registros: {len(df)}")
print(f"   ✓ Total de colunas: {len(df.columns)}")

# Verificar quais colunas foram atualizadas/criadas
colunas_calculadas = ['trim', 'consumo_esperado', 'desvio', 'risco_cracas_percentual', 'is_ultima_atualizacao']
print(f"   ✓ Colunas calculadas: {', '.join(colunas_calculadas)}")

# ============================================================================
# 10. RESULTADOS E ESTATÍSTICAS
# ============================================================================
print("\n" + "=" * 80)
print("RESULTADOS DA ANÁLISE")
print("=" * 80)

print("\n📊 MODELO BASE (sem temperatura_agua):")
print("-" * 80)
print("   Variáveis utilizadas:")
for i, var in enumerate(variaveis_modelo_base, 1):
    print(f"      {i}. {var}")

print("\n   Coeficientes:")
for feature, coef in zip(variaveis_modelo_base, model_base.coef_):
    print(f"      {feature:25s}: {coef:12.6f}")
print(f"      {'Intercepto':25s}: {model_base.intercept_:12.6f}")

print(f"\n   Métricas:")
print(f"      R² Score:                 {r2_base:.4f}")
print(f"      Registros de treino:      {len(df_treino_base)}")

if tem_temperatura and model_completo is not None:
    print("\n📊 MODELO COMPLETO (com temperatura_agua):")
    print("-" * 80)
    print("   Variáveis utilizadas:")
    for i, var in enumerate(variaveis_modelo_completo, 1):
        print(f"      {i}. {var}")
    
    print("\n   Coeficientes:")
    for feature, coef in zip(variaveis_modelo_completo, model_completo.coef_):
        print(f"      {feature:25s}: {coef:12.6f}")
    print(f"      {'Intercepto':25s}: {model_completo.intercept_:12.6f}")
    
    print(f"\n   Métricas:")
    print(f"      R² Score:                 {r2_completo:.4f}")
    print(f"      Registros de treino:      {len(df_treino_completo)}")

print("\n📊 ESTATÍSTICAS DE PREVISÕES:")
print("-" * 80)
total_com_previsao = df['consumo_esperado'].notna().sum()
print(f"   Total de registros com previsão: {total_com_previsao}")

print("\n📈 ESTATÍSTICAS DE RISCO DE CRACAS:")
print("-" * 80)
risco_valido = df['risco_cracas_percentual'].dropna()
if len(risco_valido) > 0:
    print(f"   Registros com risco:         {len(risco_valido)}")
    print(f"   Risco Médio:                 {risco_valido.mean():8.2f}%")
    print(f"   Risco Mediano:               {risco_valido.median():8.2f}%")
    print(f"   Risco Mínimo:                {risco_valido.min():8.2f}%")
    print(f"   Risco Máximo:                {risco_valido.max():8.2f}%")
    print(f"   Desvio Padrão:               {risco_valido.std():8.2f}%")
else:
    print("   ⚠ Nenhum registro com risco calculado")

print("\n📋 PREVIEW DAS 10 PRIMEIRAS LINHAS DO DATASET FINAL:")
print("-" * 80)
# Mostrar apenas colunas relevantes para melhor visualização
colunas_preview = ['sessionId', 'shipName', 'startGMTDate', 'endGMTDate', 'CONSUMED_QUANTITY', 
                   'consumo_esperado', 'desvio', 'risco_cracas_percentual', 'is_ultima_atualizacao',
                   'speedGps', 'trim', 'distance', 'duration']
colunas_disponiveis = [col for col in colunas_preview if col in df.columns]

# Configurar pandas para melhor exibição
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 20)

print(df[colunas_disponiveis].head(10).to_string(index=False))

print("\n" + "=" * 80)
print("✓ PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 80)
