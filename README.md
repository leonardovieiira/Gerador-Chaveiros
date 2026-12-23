# 🔑 Gerador de Chaveiros 3D (Bambu Lab P1S)

Interface visual local para transformar logos (**PNG, JPG ou PDF**) em chaveiros multicor `.3mf` otimizados para **Bambu Lab P1S + AMS** (camada `0.16mm`, poucas trocas de cor e matriz de purga automática).

**Criado por Leonardo Vieira.**

---

## Como usar (sem instalar Python)

1. Acesse a aba **Releases** aqui no GitHub e baixe o arquivo do seu sistema:
   - **Windows:** `Chaveiro3D.exe`
   - **macOS:** `Chaveiro3D`
2. Dê dois cliques para abrir. O navegador será aberto automaticamente em `http://127.0.0.1:8765`.
3. Arraste a logo, defina as cores na ordem do AMS, escolha a largura e clique em **Gerar Chaveiro (.3mf)**.
4. Os arquivos gerados ficam salvos na pasta `Chaveiros3D` dentro da sua pasta de usuário.

> **Aviso na primeira abertura:** como o executável não possui assinatura paga, o Windows pode exibir o SmartScreen (clique em *Mais informações → Executar assim mesmo*) e o macOS pode pedir para abrir com *Botão direito → Abrir*.
>
> **Sobre PDFs:** arquivos PNG e JPG funcionam diretamente. Para importar logos em PDF, é necessário ter o `poppler` instalado no sistema.

---

## Como rodar pelo código-fonte

```bash
pip3 install -r requirements.txt
python3 chaveiro3d_ui.py