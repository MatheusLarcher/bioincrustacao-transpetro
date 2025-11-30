import pandas as pd

# Carregar os arquivos
print("Carregando arquivos...")
df_eventos = pd.read_csv('ResultadoQueryEventos.csv')
df_consumo = pd.read_csv('ResultadoQueryConsumo.csv')

print(f"Eventos: {len(df_eventos)} linhas")
print(f"Consumo: {len(df_consumo)} linhas")

# Somar consumo por SESSION_ID (todos os tipos de combustível)
print("\nAgrupando consumo por sessão...")
df_consumo_agrupado = df_consumo.groupby('SESSION_ID')['CONSUMED_QUANTITY'].sum().reset_index()
df_consumo_agrupado.columns = ['sessionId', 'CONSUMED_QUANTITY']

print(f"Consumo agrupado: {len(df_consumo_agrupado)} sessões únicas")

# Merge dos dataframes
print("\nFazendo merge...")
df_resultado = df_eventos.merge(df_consumo_agrupado, on='sessionId', how='left')

# Função para determinar estado brasileiro por coordenadas
def get_estado_from_coords(lat, lon):
    """Retorna o estado brasileiro baseado nas coordenadas aproximadas"""
    if pd.isna(lat) or pd.isna(lon):
        return None
    
    # Se não está no Brasil (longitude entre -74 e -34, latitude entre -34 e 6)
    if lon < -74 or lon > -34 or lat < -34 or lat > 6:
        return "FORA DO BRASIL"
    
    # Mapeamento aproximado de estados por região (simplificado)
    # Baseado em bounding boxes aproximados dos estados costeiros
    
    # Rio Grande do Sul
    if lat <= -28.0 and lon >= -54 and lon <= -49:
        return "RS"
    # Santa Catarina
    if lat > -28.0 and lat <= -26.0 and lon >= -54 and lon <= -48:
        return "SC"
    # Paraná
    if lat > -26.0 and lat <= -23.5 and lon >= -55 and lon <= -48:
        return "PR"
    # São Paulo
    if lat > -25.5 and lat <= -20.0 and lon >= -53 and lon <= -44:
        return "SP"
    # Rio de Janeiro
    if lat > -23.5 and lat <= -21.0 and lon >= -45 and lon <= -40:
        return "RJ"
    # Espírito Santo
    if lat > -21.5 and lat <= -18.0 and lon >= -42 and lon <= -39:
        return "ES"
    # Bahia
    if lat > -18.5 and lat <= -9.0 and lon >= -46 and lon <= -37:
        return "BA"
    # Sergipe
    if lat > -11.5 and lat <= -9.5 and lon >= -38 and lon <= -36:
        return "SE"
    # Alagoas
    if lat > -10.5 and lat <= -8.8 and lon >= -38 and lon <= -35:
        return "AL"
    # Pernambuco
    if lat > -9.5 and lat <= -7.0 and lon >= -41 and lon <= -34:
        return "PE"
    # Paraíba
    if lat > -8.0 and lat <= -6.0 and lon >= -39 and lon <= -34:
        return "PB"
    # Rio Grande do Norte
    if lat > -7.0 and lat <= -4.8 and lon >= -38 and lon <= -34:
        return "RN"
    # Ceará
    if lat > -7.5 and lat <= -2.8 and lon >= -41 and lon <= -37:
        return "CE"
    # Piauí
    if lat > -11.0 and lat <= -2.8 and lon >= -46 and lon <= -40:
        return "PI"
    # Maranhão
    if lat > -10.5 and lat <= -1.0 and lon >= -48 and lon <= -41:
        return "MA"
    # Pará
    if lat > -10.0 and lat <= 3.0 and lon >= -58 and lon <= -46:
        return "PA"
    # Amapá
    if lat > 0 and lat <= 5.0 and lon >= -52 and lon <= -49:
        return "AP"
    
    return "BRASIL"  # Está no Brasil mas não identificou o estado específico

# Aplicar função para determinar estado
print("\nDeterminando estados por coordenadas...")
df_resultado['estado'] = df_resultado.apply(
    lambda row: get_estado_from_coords(row['decLatitude'], row['decLongitude']), 
    axis=1
)

# Reorganizar colunas (estado e CONSUMED_QUANTITY no final)
cols = [col for col in df_resultado.columns if col not in ['estado', 'CONSUMED_QUANTITY']]
cols.extend(['estado', 'CONSUMED_QUANTITY'])
df_resultado = df_resultado[cols]

# Salvar resultado
output_file = 'ResultadoQueryEventos_Completo.csv'
print(f"\nSalvando resultado em {output_file}...")
df_resultado.to_csv(output_file, index=False)

print(f"\nConcluído!")
print(f"Total de linhas: {len(df_resultado)}")
print(f"\nDistribuição de estados:")
print(df_resultado['estado'].value_counts(dropna=False))
print(f"\nConsumo - estatísticas:")
print(df_resultado['CONSUMED_QUANTITY'].describe())
