# Análise de Consumo e Risco de Cracas em Navios

Script Python para análise preditiva de consumo de combustível e detecção de risco de cracas em embarcações.

## 📋 Requisitos

- Python 3.x
- pandas
- numpy
- scikit-learn

```bash
pip install pandas numpy scikit-learn
```

## 🚀 Como Usar

1. Coloque o arquivo `ResultadoQueryEventos_Completo.csv` na mesma pasta do script
2. Execute o script:

```bash
python processar_consumo_avancado.py
```

3. O arquivo CSV será atualizado automaticamente com as novas colunas

## 📊 O Que o Script Faz

### Entrada
- Lê dados de operação dos navios do arquivo `ResultadoQueryEventos_Completo.csv`

### Processamento
1. **Calcula trim**: diferença entre calado de popa e proa (`aftDraft - fwdDraft`)
2. **Treina 2 modelos de regressão linear**:
   - Modelo BASE: sem temperatura da água
   - Modelo COMPLETO: com temperatura da água
3. **Prevê consumo esperado**: usa o modelo apropriado conforme disponibilidade de dados
4. **Calcula desvio**: diferença entre consumo real e esperado
5. **Calcula risco de cracas**: percentual de desvio em relação ao consumo esperado
6. **Identifica última atualização**: marca o evento mais recente com risco válido por navio

### Saída
Arquivo CSV atualizado com novas colunas:
- `trim`: diferença de calado
- `consumo_esperado`: previsão do modelo (mínimo 0.01)
- `desvio`: consumo real - consumo esperado (mínimo 0)
- `risco_cracas_percentual`: desvio/consumo esperado (formato decimal 0-1)
- `is_ultima_atualizacao`: True se é o último evento com risco válido do navio

## 🔍 Variáveis Utilizadas

**Modelo BASE** (sempre usado):
- speedGps
- trim
- distance
- duration
- beaufortScale

**Modelo COMPLETO** (quando temperatura disponível):
- Todas as variáveis do modelo BASE
- temperatura_agua

## ⚠️ Regras de Cálculo

### Consumo Esperado
- Valor mínimo: 0.01 (evita valores negativos)

### Desvio
- Valor mínimo: 0 (desvios negativos = 0)
- Apenas desvios positivos indicam risco

### Risco de Cracas
- Fórmula: `(desvio / consumo_esperado) * 100`
- Valor máximo: 100% (1.0 em decimal)
- Risco = 0 se consumo esperado < 0.01
- Formato final: decimal (0 a 1)

### Última Atualização
- Marca apenas eventos com `risco_cracas_percentual > 0`
- Um registro por navio (o mais recente com risco válido)
- Útil para análise apenas dos dados atuais

## 📈 Exemplo de Uso dos Dados

```python
import pandas as pd

# Carregar dados processados
df = pd.read_csv('ResultadoQueryEventos_Completo.csv')

# Filtrar apenas últimas atualizações com risco
ultimas = df[df['is_ultima_atualizacao'] == True]

# Navios com alto risco (> 50%)
alto_risco = ultimas[ultimas['risco_cracas_percentual'] > 0.5]

print(f"Navios com alto risco: {len(alto_risco)}")
print(alto_risco[['shipName', 'risco_cracas_percentual', 'desvio']])
```

## 📝 Estatísticas Exibidas

O script exibe ao final:
- Coeficientes dos modelos de regressão
- R² Score de cada modelo
- Estatísticas de risco (média, mediana, mín, máx, desvio padrão)
- Número de navios e últimas atualizações marcadas
- Preview dos dados processados

## 🎯 Objetivo

Identificar navios com consumo acima do esperado, indicando possível presença de cracas no casco que aumentam a resistência e o consumo de combustível.
