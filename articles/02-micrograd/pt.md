# Como uma máquina aprende: backpropagation do zero, um número de cada vez

*Série "LLM Bilíngue do Zero" · Artigo 2 · [Read in English](en.md) · [Publicado no Medium](https://medium.com/@luizcampos331/como-uma-m%C3%A1quina-aprende-backpropagation-do-zero-um-n%C3%BAmero-de-cada-vez-2f12f974223c)*

![Uma página de caderno de laboratório com a curva real de loss da minha rede neural minúscula: 5,2305 com pesos aleatórios, caindo a cada passo até 0,0903 depois de 19 ajustes, 41 parâmetros](cover-pt.png)

```
Step 0: loss = 5.2305
Step 1: loss = 2.7047
Step 2: loss = 1.8460
...
Step 19: loss = 0.0903
```

Isso é uma rede neural aprendendo. Ela tem 41 números dentro, começa com todos aleatórios e, em 20 passos, o erro dela cai de 5,2305 para 0,0903. Aqui não tem PyTorch nem NumPy. Cada um desses 41 números é um objeto de uma classe Python que eu escrevi, a `Value`, e a própria classe descobre para que lado empurrar cada número.

No artigo anterior, o modelo aprendia contando. Contar não escala: uma tabela que olhasse 10 caracteres para trás precisaria de uns 5,6 quatrilhões de células. Modelos de verdade não contam. Eles começam com números aleatórios e vão ajustando esses números, um pouco de cada vez, até as previsões melhorarem. Este artigo é sobre o maquinário que diz *como* ajustar: gradientes e backpropagation (retropropagação).

## O problema

Para melhorar um modelo, você precisa responder uma pergunta para cada número que existe dentro dele: "se eu aumentar este número um pouquinho, o erro sobe ou desce, e quanto?". Essa resposta é o **gradiente** daquele número. Com o gradiente na mão, treinar é simples: mover cada número um passo pequeno na direção que diminui o erro, e repetir.

Um GPT tem bilhões de números. Fazer essa pergunta um número de cada vez, na tentativa e erro, seria lento demais. O **backpropagation** responde para todos de uma vez, numa única passada de trás para frente pela conta. O PyTorch faz isso por você com uma chamada a `loss.backward()`. Nesta missão eu abri a caixa uma vez, para nunca mais tratar isso como mágica.

A minha referência de estudo foi a aula [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0), do Andrej Karpathy. Como no primeiro artigo, não copiei o código do vídeo. Escrevi o meu, com TDD (test-driven development: escrever o teste antes do código). A missão terminou com 33 testes verdes, em 36 commits.

## Derivada é uma pergunta prática

A palavra "derivada" me assustava mais do que a ideia. A ideia é: se eu mexer um pouquinho nesta entrada, quanto a saída se mexe?

O primeiro teste que escrevi usa a expressão pequena do vídeo do Karpathy:

```
a = 2, b = -3, c = 10, f = -2
e = a * b      # -6
d = e + c      #  4
L = d * f      # -8
```

`L` dá -8. Agora mexe o `a` de 2 para 2,001 e refaz a conta: `e` = -6,003, `d` = 3,997, `L` = -7,994. O `L` subiu 0,006, seis vezes o empurrão. Então o gradiente de `L` em relação a `a` é 6. Gradiente é só isso: o quanto a saída é sensível a uma entrada, escrito como `a.grad = 6`.

Fazer esse empurrão para cada número é o jeito lento. O jeito rápido usa uma regra por operação.

## Uma regra local por operação

Cada operação só precisa saber passar o gradiente para as próprias entradas:

- **Soma** (`d = e + c`): as duas entradas recebem o gradiente da saída sem mudança. Se o `d` andou 1, foi porque o `e` ou o `c` andou 1.
- **Multiplicação** (`L = d * f`): cada entrada recebe o valor da *outra* entrada vezes o gradiente da saída. Se o `f` vale -2, mexer 1 no `d` mexe -2 no `L`.

Depois é só encadear, da saída de volta para as entradas. Essa é a **regra da cadeia**: multiplicar as sensibilidades locais ao longo do caminho. O `L.grad` começa em 1. A multiplicação dá ao `d` o valor de `f`, então `d.grad` = -2. A soma passa isso para o `e` sem mudança: `e.grad` = -2. A multiplicação `e = a * b` dá ao `a` o valor de `b` vezes -2: `a.grad` = -3 × -2 = 6. O mesmo 6 do empurrão, sem empurrar nada.

Na minha classe `Value`, cada operação cria o resultado e pendura nele uma funçãozinha, a `_backward`, que conhece a sua regra local. Esta é a multiplicação:

```python
def __mul__(self, other: "Value | float") -> "Value":
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other))

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = _backward
    return out
```

O `out` lembra dos pais, `(self, other)`, então a expressão vai montando um grafo de objetos enquanto você calcula. A `_backward` é um closure (uma função que lembra das variáveis em volta dela): ela continua conhecendo `self`, `other` e `out` muito depois de o `__mul__` ter retornado. O mesmo padrão se repete na soma, na subtração, na potência e no `tanh`.

O `tanh` é a única operação não linear. Ele espreme qualquer número no intervalo de -1 a 1, e a regra local dele é `1 - out.data ** 2`. Um teste com o neurônio de exemplo do Karpathy (`tanh(2 × -3 + 0 × 1 + 6,8814)` ≈ 0,7071) confere que o backward dá aos pesos os grads 1 e 0, ao bias 0,5 e à entrada `x1` -1,5.

## Por que `+=` e não `=`

Repara no `+=` dentro da `_backward`. Um teste deixou isso concreto para mim:

```python
a = Value(2)
b = a + a
b.backward()
assert a.grad == 2
```

O `a` é usado duas vezes. Cada uso manda um gradiente de 1 de volta para o `a`, e as duas contribuições precisam ser somadas. Com `=`, a segunda apagaria a primeira e o `a.grad` daria 1. Numa rede neural, o mesmo peso alimenta várias contas, então isso não é caso raro: acontece o tempo todo.

## Por que a ordem importa

Um nó só pode passar o gradiente para trás depois de receber *tudo* dos nós que usam ele. Se o `d` roda a `_backward` antes de o `L` preencher o `d.grad`, ele passa um zero.

A solução é visitar o grafo em **ordem topológica**: cada nó vem depois de todos os nós de que ele depende. De trás para frente, isso dá a ordem segura para o backward:

```python
def backward(self) -> None:
    topo = []
    visited = set()

    def build(v):
        if v not in visited:
            visited.add(v)
            for parent in v._prev:
                build(parent)
            topo.append(v)

    build(self)
    self.grad = 1.0
    for node in reversed(topo):
        node._backward()
```

O `build` só adiciona um nó depois de ter adicionado todos os pais dele. Percorrer a lista ao contrário começa pela saída e só chega a um nó depois de passar por tudo que consome ele.

## A ponte com OOP

Esta é a missão mais orientada a objetos do projeto. A sobrecarga de operadores (`__add__`, `__mul__`) transforma aritmética comum numa árvore de objetos, cada nó carrega o próprio comportamento num closure, e o `backward()` é um percurso de grafo. Se você já usou npm, é o mesmo problema de instalar pacotes na ordem das dependências, só que percorrido ao contrário.

A rede em cima disso é composição pura. Um `Neuron` tem um peso por entrada mais um bias, todos `Value`s, e devolve `tanh(w1*x1 + ... + wn*xn + b)`. Uma `Layer` é uma lista de neurônios que recebem as mesmas entradas. Um `MLP` (multi-layer perceptron, ou perceptron de várias camadas) é uma lista de camadas em que as saídas de uma são as entradas da próxima. Cada classe tem um método `parameters()` que só pergunta para as suas partes:

```python
def parameters(self) -> list[Value]:
    return [param for layer in self.layers for param in layer.parameters()]
```

Os meus testes conferem isso com `is`, e não com `==`: o loop de treino precisa receber os *mesmos* objetos que moram dentro dos neurônios, não cópias. Mexer numa cópia não treinaria nada.

## O loop de treino

Os dados são o exemplo de brinquedo do Karpathy: 4 entradas com 3 números cada, e um alvo de 1 ou -1 para cada uma.

```python
xs = [[2, 3, -1], [3, -1, 0.5], [0.5, 1, 1], [1, 1, -1]]
ys = [1, -1, -1, 1]
```

A rede é `MLP(3, [4, 4, 1])`: 3 entradas, duas camadas de 4 neurônios e um neurônio de saída. São 41 parâmetros (16 + 20 + 5). O erro é a **loss** (a medida de erro que o treino tenta diminuir): aqui, a soma de `(previsão - alvo) ** 2` nos 4 exemplos. Elevar ao quadrado deixa todo erro positivo, e erros grandes custam mais.

Um passo de treino são quatro movimentos:

```python
def train_step(
    mlp: MLP,
    xs: Sequence[Sequence[float]],
    ys: Sequence[float],
    learning_rate: float,
) -> Value:
    predictions: list[Value] = []
    for x in xs:
        output = mlp(x)
        predictions.append(output[0])

    for param in mlp.parameters():
        param.grad = 0

    loss = squared_error_loss(predictions, ys)
    loss.backward()

    for param in mlp.parameters():
        param.data -= learning_rate * param.grad
    return loss
```

**Forward**: passar as 4 entradas pela rede. **Zerar os grads**. **Backward**: preencher todos os gradientes a partir da loss. **Update**: mover cada parâmetro um passo pequeno *contra* o gradiente, porque o gradiente aponta para onde a loss sobe. O tamanho do passo é a **learning rate** (taxa de aprendizado), 0,05 aqui. Isso é o **gradient descent** (descida do gradiente): descer a ladeira da loss, um passo pequeno de cada vez.

## O experimento

O `run.py` fixa a seed (`random.seed(42)`, para os pesos iniciais "aleatórios" serem os mesmos em toda execução), monta a rede e chama o `train_step` 20 vezes:

![Saída do run.py: a loss vai de 5,2305 no passo 0 para 0,0903 no passo 19](run-output.png)

A loss cai em todos os passos, sem subir nenhuma vez. Os primeiros passos são grandes (5,2305 → 2,7047 → 1,8460), e depois a curva achata conforme a rede chega perto dos alvos: a capa deste artigo é essa mesma curva. A loss impressa no passo `n` é calculada antes do ajuste daquele passo, então 0,0903 é o erro depois de 19 ajustes.

## Conferindo com o PyTorch

Uma loss caindo mostra que alguma coisa está aprendendo. Não prova que os gradientes estão certos. Então comparei o meu motor com o PyTorch na mesmíssima rede: montei o meu MLP com a seed 42, copiei os 41 pesos iniciais para tensores do PyTorch (em float64, a mesma precisão de um `float` do Python) e deixei cada biblioteca calcular a loss e os gradientes por conta própria.

```python
h = torch.tensor(XS, dtype=torch.float64)  # as 4 entradas num tensor 4x3
for weights, biases in layers:  # os meus pesos, copiados camada por camada
    h = torch.tanh(h @ weights.T + biases)
targets = torch.tensor(YS, dtype=torch.float64)
loss = ((h[:, 0] - targets) ** 2).sum()
loss.backward()
```

Os dois deram loss 5,230517512042235, dígito por dígito. Nos 41 gradientes, a maior diferença foi 1,3e-15, que é ruído de arredondamento no último dígito de um float. Depois treinei os dois por 20 passos com learning rate 0,05: as duas curvas de loss batem até a quarta casa decimal em todos os passos, com maior diferença de 4,4e-16. A comparação inteira está em [`missions/02-micrograd/compare_torch.py`](https://github.com/luizcampos331/bilingual-llm-from-scratch/blob/main/missions/02-micrograd/compare_torch.py) e roda com `uv run python missions/02-micrograd/compare_torch.py`. A classe `Value` e o `loss.backward()` do PyTorch calculam a mesma coisa. O PyTorch só faz isso em tensores inteiros de uma vez, que é o assunto do próximo artigo.

## Onde eu errei

O erro mais instrutivo desta missão foi num teste, não no código.

Esquecer de zerar os gradientes é, segundo o meu plano de estudos, o bug mais comum de todos, e acontece no PyTorch também. Por causa do `+=`, cada `backward()` *soma* no que já está no `grad`. Sem zerar, o segundo passo usa os gradientes do primeiro mais os dele. Então escrevi um teste para isso: rodar o `train_step` duas vezes com learning rate 0 (para os pesos nunca mudarem) e esperar que os gradientes depois do segundo passo sejam iguais aos do primeiro.

Deu verde de cara. Parece boa notícia, mas o meu `train_step` já tinha o laço que zera, então o teste nunca tinha visto o bug que ele deveria pegar. Teste que nunca falhou não prova nada. Comentei o laço que zera e rodei de novo. Agora falhou pelo motivo certo: os 41 gradientes ficaram diferentes, cada um exatamente o dobro. O primeiro foi de -1,3722 para -2,7445. Descomentei o laço e voltou a ficar verde, desta vez de verdade.

O mesmo teste guardava uma segunda surpresa. Mesmo zerando, comparar as duas listas com `==` não é seguro. Na minha execução, o primeiro gradiente saiu `-1.3722609374247603` num passo e `-1.3722609374247599` no outro: uma diferença de 4,4e-16, no último dígito. O motivo é que cada `Value` guarda os pais num `set` do Python, e a ordem de um set de objetos pode mudar de um forward para o outro. Quando um gradiente é a soma de várias contribuições, somar floats em outra ordem pode mudar o último dígito. O teste compara com `pytest.approx`, que aceita esse ruído. É a mesma lição do `set` no primeiro artigo, por outro ângulo.

Duas armadilhas menores, para quem for escrever a sua versão:

- **O `sum()` precisa de `__radd__`.** O `sum()` do Python começa do `0`, então o primeiro movimento dele é `0 + Value`, com um número comum à esquerda. Isso só funciona se a `Value` implementar `__radd__`. Mesmo assim, o verificador de tipos lê o resultado como `Value | Literal[0]`, porque o `sum()` de uma lista vazia devolve o int 0. Eu não quis silenciar o aviso, então a loss começa a soma de `Value(0)`: agora o resultado é sempre uma `Value`.
- **O expoente não é um nó.** Em `x ** 2`, o 2 é um número comum, não algo que a gente treina, então o `__pow__` registra só o `self` como pai. A regra local dele é `other * self.data ** (other - 1)`: com `x` = 3, `x ** 2` dá `x.grad` = 2 × 3 = 6.

## O que vem a seguir

A minha `Value` guarda um número por objeto. Isso basta para 41 parâmetros e 4 exemplos, mas os nomes do primeiro artigo têm 228.146 bigramas, e um objeto Python por número não vai longe. O próximo artigo troca o meu motor pelos tensores do PyTorch, que fazem o mesmo forward e backward em arrays inteiros de uma vez, e refaz o bigrama do primeiro artigo como rede neural.

Para rodar tudo você mesmo, a partir da raiz do repositório:

```
uv run python missions/02-micrograd/run.py
```

Roda em uma fração de segundo no meu M3 (o chip do Mac) e imprime as 20 losses acima.

---

*Código: [github.com/luizcampos331/bilingual-llm-from-scratch](https://github.com/luizcampos331/bilingual-llm-from-scratch) · [English version](en.md) · Referência: [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) e [micrograd](https://github.com/karpathy/micrograd), de Andrej Karpathy · Texto sob CC BY 4.0*
