# Projeto: Síntese de Imagens com DCGAN (Anime Faces)

## 📌 Sobre o Projeto
Este repositório contém a implementação de uma Deep Convolutional Generative Adversarial Network (DCGAN) desenvolvida para a disciplina de Machine Learning / Aprendizado por Reforço. O objetivo central é treinar um modelo gerativo capaz de sintetizar rostos de personagens de anime em resolução 64x64, utilizando imagens coloridas (RGB), a partir de ruído aleatório no espaço latente.

## 🚧 Desafios e Decisões de Projeto (A Realidade do Treinamento)
O desenvolvimento e treinamento de Redes Adversariais Generativas (GANs) é notório por sua instabilidade. Durante este projeto, diversas abordagens foram testadas até atingirmos o resultado ideal:

* **O Desafio do Dataset e Estrutura de Diretórios:** Inicialmente, testamos diferentes imagens e fontes de dados. Houve dificuldades técnicas quanto à leitura correta de diretórios ocultos e subpastas no ambiente do Kaggle utilizando a função `ImageFolder` do PyTorch (resultando em erros de *FileNotFound*). A estabilidade foi alcançada ao isolar e referenciar o caminho absoluto do *Anime Face Dataset*, garantindo uma curadoria de dados limpa (imagens já centralizadas e cortadas).
* **Testes de Épocas e Overfitting (O Colapso de Modo):** A principal experimentação ocorreu na definição do tempo de treinamento. Inicialmente, a meta era treinar a rede por **150 a 250 épocas** para extrair o máximo de detalhes. Contudo, os testes práticos demonstraram que o excesso de treinamento corrompe a rede. Ao testar 150 épocas, o modelo sofreu um colapso matemático crítico na época 149 (A Perda do Discriminador - *Loss D* - atingiu valores extremos de erro, enquanto a *Loss G* foi a zero).
* **A Solução (Ponto Ideal):** O modelo entrou em *Mode Collapse* (colapso de modo) nas épocas mais altas, gerando aberrações visuais. Para garantir o equilíbrio dinâmico entre o Gerador e o Discriminador, o treinamento foi estabilizado em **100 épocas**. Adotamos também uma estratégia de *Checkpoints*, salvando os pesos da rede (arquivos `.pth`) a cada 50 épocas para garantir *backups* de estados saudáveis do modelo.

## ⚙️ Arquitetura Técnica
* **Gerador:** Utiliza camadas `ConvTranspose2d` com `BatchNorm2d` e ativação `ReLU` para expandir um vetor latente (tamanho 100) até uma imagem RGB 3x64x64.
* **Discriminador:** Rede convolucional clássica (`Conv2d`) com ativação `LeakyReLU` e `Dropout` para classificar imagens como reais ou falsas.
* **Otimizador:** Adam Optimizer, com `Learning Rate = 0.0002` e `Beta1 = 0.5` para mitigar oscilações violentas durante a descida do gradiente.

## 📊 Resultados Finais
O notebook anexo consolida o treinamento automatizado, gerando não apenas os modelos matemáticos, mas também:
1. **Curva de Aprendizado:** Um gráfico final plotando o histórico da *Loss D* (Polícia) e *Loss G* (Impostor), evidenciando a convergência e a disputa adversarial.
2. **Síntese Visual:** Uma grade gerada na época 100 provando que a rede superou a fase de ruído inicial ("borrões") e conseguiu definir traços característicos de anime (olhos grandes, formatos de rosto e diferentes cores de cabelo) sem repetir as imagens originais do dataset.

## 🚀 Como Executar
O código foi estruturado para ser executado integralmente de forma linear. Recomenda-se o uso de aceleradores de hardware (GPU T4 x2) em plataformas como o Kaggle para que o processamento das 100 épocas seja concluído em tempo hábil.
