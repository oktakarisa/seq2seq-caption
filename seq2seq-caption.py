#!/usr/bin/env python3
"""
Machine translation and image captioning using an executable Python script taken from a notebook is the Seq2Seq assignment.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================================
# Problem 1: Machine Translation (English to French)
# ============================================================================

def problem1_machine_translation():
    print("\n" + "="*70)
    print("Problem 1: Machine Translation (English to French)")
    print("="*70)
    
    from keras.models import Model
    from keras.layers import Input, LSTM, Dense
    
    # Data Loading and Preprocessing
    print("\n[Step 1] Loading and preprocessing data...")
    batch_size = 64
    epochs = 3
    latent_dim = 256
    num_samples = 3000
    data_path = 'data/fra.txt'
    
    input_texts = []
    target_texts = []
    input_characters = set()
    target_characters = set()
    
    with open(data_path, 'r', encoding='utf-8') as f:
        lines = f.read().split('\n')
    
    for line in lines[:min(num_samples, len(lines) - 1)]:
        try:
            parts = line.split('\t')
            if len(parts) >= 2:
                input_text, target_text = parts[0], parts[1]
                target_text = '\t' + target_text + '\n'
                input_texts.append(input_text)
                target_texts.append(target_text)
                for char in input_text:
                    input_characters.add(char)
                for char in target_text:
                    target_characters.add(char)
        except:
            continue
    
    input_characters = sorted(list(input_characters))
    target_characters = sorted(list(target_characters))
    num_encoder_tokens = len(input_characters)
    num_decoder_tokens = len(target_characters)
    max_encoder_seq_length = max([len(txt) for txt in input_texts])
    max_decoder_seq_length = max([len(txt) for txt in target_texts])
    
    print(f'Samples: {len(input_texts)}')
    print(f'Input tokens: {num_encoder_tokens}, Output tokens: {num_decoder_tokens}')
    print(f'Max input length: {max_encoder_seq_length}, Max output length: {max_decoder_seq_length}')
    
    input_token_index = dict([(char, i) for i, char in enumerate(input_characters)])
    target_token_index = dict([(char, i) for i, char in enumerate(target_characters)])
    reverse_target_char_index = dict((i, char) for char, i in target_token_index.items())
    
    encoder_input_data = np.zeros((len(input_texts), max_encoder_seq_length, num_encoder_tokens), dtype='float32')
    decoder_input_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype='float32')
    decoder_target_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype='float32')
    
    for i, (input_text, target_text) in enumerate(zip(input_texts, target_texts)):
        for t, char in enumerate(input_text):
            encoder_input_data[i, t, input_token_index[char]] = 1.0
        if len(input_text) < max_encoder_seq_length:
            encoder_input_data[i, len(input_text):, input_token_index[' ']] = 1.0
        for t, char in enumerate(target_text):
            decoder_input_data[i, t, target_token_index[char]] = 1.0
            if t > 0:
                decoder_target_data[i, t - 1, target_token_index[char]] = 1.0
        if len(target_text) < max_decoder_seq_length:
            decoder_input_data[i, len(target_text):, target_token_index[' ']] = 1.0
            decoder_target_data[i, len(target_text)-1:, target_token_index[' ']] = 1.0
    
    # Model Building and Training
    print("\n[Step 2] Building and training model...")
    encoder_inputs = Input(shape=(None, num_encoder_tokens))
    encoder = LSTM(latent_dim, return_state=True)
    encoder_outputs, state_h, state_c = encoder(encoder_inputs)
    encoder_states = [state_h, state_c]
    
    decoder_inputs = Input(shape=(None, num_decoder_tokens))
    decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)
    decoder_outputs, _, _ = decoder_lstm(decoder_inputs, initial_state=encoder_states)
    decoder_dense = Dense(num_decoder_tokens, activation='softmax')
    decoder_outputs = decoder_dense(decoder_outputs)
    
    model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
    model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
    
    history = model.fit(
        [encoder_input_data, decoder_input_data], 
        decoder_target_data,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.2,
        verbose=1
    )
    
    model.save('s2s.h5')
    
    # Plotting
    print("\n[Step 3] Saving training plots...")
    os.makedirs('plots', exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Model Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('plots/problem1_training_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Inference and Testing
    print("\n[Step 4] Testing translations...")
    encoder_inputs_inf = model.input[0]
    encoder_outputs_inf, state_h_enc, state_c_enc = model.layers[2].output
    encoder_states_inf = [state_h_enc, state_c_enc]
    encoder_model = Model(encoder_inputs_inf, encoder_states_inf)
    
    decoder_inputs_inf = model.input[1]
    decoder_state_input_h = Input(shape=(latent_dim,))
    decoder_state_input_c = Input(shape=(latent_dim,))
    decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]
    decoder_lstm_inf = model.layers[3]
    decoder_outputs_inf, state_h_dec, state_c_dec = decoder_lstm_inf(decoder_inputs_inf, initial_state=decoder_states_inputs)
    decoder_states_inf = [state_h_dec, state_c_dec]
    decoder_dense_inf = model.layers[4]
    decoder_outputs_inf = decoder_dense_inf(decoder_outputs_inf)
    decoder_model = Model([decoder_inputs_inf] + decoder_states_inputs, [decoder_outputs_inf] + decoder_states_inf)
    
    def decode_sequence(input_seq):
        states_value = encoder_model.predict(input_seq, verbose=0)
        target_seq = np.zeros((1, 1, num_decoder_tokens))
        target_seq[0, 0, target_token_index['\t']] = 1.0
        stop_condition = False
        decoded_sentence = ''
        while not stop_condition:
            output_tokens, h, c = decoder_model.predict([target_seq] + states_value, verbose=0)
            sampled_token_index = np.argmax(output_tokens[0, -1, :])
            sampled_char = reverse_target_char_index[sampled_token_index]
            decoded_sentence += sampled_char
            if sampled_char == '\n' or len(decoded_sentence) > max_decoder_seq_length:
                stop_condition = True
            target_seq = np.zeros((1, 1, num_decoder_tokens))
            target_seq[0, 0, sampled_token_index] = 1.0
            states_value = [h, c]
        return decoded_sentence
    
    print("\nTranslation Results:")
    print("=" * 50)
    test_indices = [0, 1, 2, 3, 4, 10, 20]
    for seq_index in test_indices:
        if seq_index >= len(input_texts):
            continue
        input_seq = encoder_input_data[seq_index:seq_index+1]
        decoded_sentence = decode_sequence(input_seq)
        print(f"Input:    {input_texts[seq_index]}")
        print(f"Expected: {target_texts[seq_index][1:-1]}")
        print(f"Decoded:  {decoded_sentence.strip()}")
        print("-" * 50)
    
    print("\nProblem 1 completed!")
    return model


# ============================================================================
# Problem 2: Image Captioning
# ============================================================================

def problem2_image_captioning():
    print("\n" + "="*70)
    print("Problem 2: Image Captioning")
    print("="*70)
    
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as transforms
    from torch.nn.utils.rnn import pack_padded_sequence
    from PIL import Image
    import pickle
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    class Vocabulary(object):
        def __init__(self):
            self.word2idx = {}
            self.idx2word = {}
            self.idx = 0
    
        def add_word(self, word):
            if not word in self.word2idx:
                self.word2idx[word] = self.idx
                self.idx2word[self.idx] = word
                self.idx += 1
    
        def __call__(self, word):
            if not word in self.word2idx:
                return self.word2idx['<unk>']
            return self.word2idx[word]
    
        def __len__(self):
            return len(self.word2idx)
    
    class EncoderCNN(nn.Module):
        def __init__(self, embed_size):
            super(EncoderCNN, self).__init__()
            resnet = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)
            modules = list(resnet.children())[:-1]
            self.resnet = nn.Sequential(*modules)
            self.linear = nn.Linear(resnet.fc.in_features, embed_size)
            self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)
            
        def forward(self, images):
            with torch.no_grad():
                features = self.resnet(images)
            features = features.reshape(features.size(0), -1)
            features = self.bn(self.linear(features))
            return features
    
    class DecoderRNN(nn.Module):
        def __init__(self, embed_size, hidden_size, vocab_size, num_layers, max_seq_length=20):
            super(DecoderRNN, self).__init__()
            self.embed = nn.Embedding(vocab_size, embed_size)
            self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
            self.linear = nn.Linear(hidden_size, vocab_size)
            self.max_seg_length = max_seq_length
            
        def forward(self, features, captions, lengths):
            embeddings = self.embed(captions)
            embeddings = torch.cat((features.unsqueeze(1), embeddings), 1)
            packed = pack_padded_sequence(embeddings, lengths, batch_first=True) 
            hiddens, _ = self.lstm(packed)
            outputs = self.linear(hiddens[0])
            return outputs
        
        def sample(self, features, states=None):
            sampled_ids = []
            inputs = features.unsqueeze(1)
            for i in range(self.max_seg_length):
                hiddens, states = self.lstm(inputs, states)
                outputs = self.linear(hiddens.squeeze(1))
                _, predicted = outputs.max(1)
                sampled_ids.append(predicted)
                inputs = self.embed(predicted)
                inputs = inputs.unsqueeze(1)
            sampled_ids = torch.stack(sampled_ids, 1)
            return sampled_ids
    
    print("\n[Step 1] Loading models...")
    embed_size = 256
    hidden_size = 512
    num_layers = 1
    
    with open('data/vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
    
    encoder = EncoderCNN(embed_size).eval()
    decoder = DecoderRNN(embed_size, hidden_size, len(vocab), num_layers)
    
    encoder.load_state_dict(torch.load('models/encoder-5-3000.pkl', map_location=device))
    decoder.load_state_dict(torch.load('models/decoder-5-3000.pkl', map_location=device))
    
    encoder = encoder.to(device)
    decoder = decoder.to(device)
    
    print(f"Models loaded successfully on {device}")
    print(f"Vocabulary size: {len(vocab)}")
    
    print("\n[Step 2] Processing images...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225))
    ])
    
    def load_image(image_path, transform=None):
        image = Image.open(image_path).convert('RGB')
        image = image.resize([224, 224], Image.LANCZOS)
        if transform is not None:
            image = transform(image).unsqueeze(0)
        return image
    
    def generate_caption(image_path):
        image = load_image(image_path, transform)
        image_tensor = image.to(device)
        
        feature = encoder(image_tensor)
        sampled_ids = decoder.sample(feature)
        sampled_ids = sampled_ids[0].cpu().numpy()
        
        sampled_caption = []
        for word_id in sampled_ids:
            word = vocab.idx2word[word_id]
            sampled_caption.append(word)
            if word == '<end>':
                break
        
        sentence = ' '.join(sampled_caption)
        return sentence
    
    print("\n[Step 3] Generating captions...")
    test_images_dir = 'data/test_images'
    image_files = [f for f in os.listdir(test_images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    print("\nImage Captioning Results:")
    print("=" * 70)
    
    results_summary = []
    
    for img_file in image_files:
        image_path = os.path.join(test_images_dir, img_file)
        caption = generate_caption(image_path)
        
        print(f"\nImage: {img_file}")
        print(f"Generated Caption: {caption}")
        print("-" * 70)
        
        results_summary.append({'image': img_file, 'caption': caption})
        
        image = Image.open(image_path)
        plt.figure(figsize=(10, 6))
        plt.imshow(image)
        plt.axis('off')
        plt.title(f'Caption: {caption}', fontsize=12, pad=10)
        plt.tight_layout()
        os.makedirs('plots', exist_ok=True)
        plt.savefig(f'plots/problem2_{img_file}_caption.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print("\n" + "=" * 70)
    print("Summary of Generated Captions:")
    print("=" * 70)
    for result in results_summary:
        print(f"{result['image']}: {result['caption']}")
    print("\nProblem 2 completed!")
    return encoder, decoder


# ============================================================================
# Problem 3: Keras Implementation
# ============================================================================

def problem3_keras_implementation():
    print("\n" + "="*70)
    print("Problem 3: Keras Implementation")
    print("="*70)
    
    from keras.models import Model
    from keras.layers import Input, Dense, LSTM, Embedding, BatchNormalization, Reshape
    from keras.applications import ResNet152
    import keras
    
    print("\n[Step 1] Creating Keras models...")
    embed_size = 256
    hidden_size = 512
    num_layers = 1
    vocab_size = 9956
    max_seq_length = 20
    
    def create_keras_encoder(embed_size):
        base_model = ResNet152(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        base_model.trainable = False
        
        image_input = Input(shape=(224, 224, 3), name='image_input')
        x = base_model(image_input, training=False)
        x = keras.layers.GlobalAveragePooling2D()(x)
        x = Dense(embed_size, name='encoder_linear')(x)
        x = BatchNormalization(momentum=0.01, name='encoder_bn')(x)
        encoder_model = Model(inputs=image_input, outputs=x, name='encoder')
        return encoder_model
    
    def create_keras_decoder(embed_size, hidden_size, vocab_size, num_layers, max_seq_length):
        feature_input = Input(shape=(embed_size,), name='feature_input')
        caption_input = Input(shape=(max_seq_length,), name='caption_input')
        
        feature_embed = Dense(embed_size, activation='tanh')(feature_input)
        feature_embed = Reshape((1, embed_size))(feature_embed)
        
        word_embed = Embedding(vocab_size, embed_size, mask_zero=True, name='decoder_embed')(caption_input)
        
        combined = keras.layers.concatenate([feature_embed, word_embed], axis=1)
        
        lstm = LSTM(hidden_size, return_sequences=True, return_state=True, name='decoder_lstm')
        lstm_out, _, _ = lstm(combined)
        
        output = Dense(vocab_size, activation='softmax', name='decoder_linear')(lstm_out)
        
        decoder_model = Model(inputs=[feature_input, caption_input], outputs=output, name='decoder')
        return decoder_model
    
    encoder_keras = create_keras_encoder(embed_size)
    decoder_keras = create_keras_decoder(embed_size, hidden_size, vocab_size, num_layers, max_seq_length)
    
    print("\nKeras Encoder Architecture:")
    encoder_keras.summary()
    print("\nKeras Decoder Architecture:")
    decoder_keras.summary()
    
    print("\nProblem 3 completed!")
    return encoder_keras, decoder_keras


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("Seq2Seq Assignment - Complete Implementation")
    print("="*70)
    
    # Run Problem 1
    try:
        model = problem1_machine_translation()
    except Exception as e:
        print(f"Problem 1 failed: {e}")
    
    # Run Problem 2
    try:
        encoder, decoder = problem2_image_captioning()
    except Exception as e:
        print(f"Problem 2 failed: {e}")
    
    # Run Problem 3
    try:
        encoder_keras, decoder_keras = problem3_keras_implementation()
    except Exception as e:
        print(f"Problem 3 failed: {e}")
    
    print("\n" + "="*70)
    print("All problems completed!")
    print("="*70)

