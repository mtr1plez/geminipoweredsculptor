# -*- coding: utf-8 -*-
"""
Context-Aware Pipeline Runner
Запускает весь обновленный pipeline с одной командой
"""
import os
import sys
from pathlib import Path


def check_file_exists(path: str, name: str) -> bool:
    """Проверка существования файла"""
    if Path(path).exists():
        print(f"   ✅ {name}")
        return True
    else:
        print(f"   ❌ {name} - НЕ НАЙДЕН")
        return False


def check_prerequisites():
    """Проверка всех необходимых файлов"""
    print("🔍 Проверка prerequisites...\n")
    
    # Базовые файлы (должны быть)
    from utils import load_config
    cfg = load_config()
    
    cache_dir = cfg["paths"]["cache_dir"]
    
    required = {
        "scene_index.json": os.path.join(cache_dir, "scene_index.json"),
        "transcript.json": os.path.join(cache_dir, "transcript.json"),
        "embeddings.npy": os.path.join(cache_dir, "embeddings.npy"),
    }
    
    all_ok = True
    for name, path in required.items():
        if not check_file_exists(path, name):
            all_ok = False
    
    if not all_ok:
        print("\n❌ Базовые файлы отсутствуют!")
        print("   Запусти базовый pipeline:")
        print("   1. python src/video_indexer.py")
        print("   2. python src/audio_transcriber.py")
        return False
    
    # Опциональные но рекомендуемые
    print("\n🔍 Опциональные файлы:")
    
    optional = {
        "transcript_segmented.json": os.path.join(cache_dir, "transcript_segmented.json"),
        "character_frames.json": os.path.join(cache_dir, "character_frames.json"),
    }
    
    for name, path in optional.items():
        check_file_exists(path, name)
    
    return True


def run_enrichment():
    """Запуск обогащения сцен"""
    print("\n" + "="*60)
    print("🎬 ШАГ 1: Scene Enrichment (Gemini Vision)")
    print("="*60 + "\n")
    
    print("Это займет ~10-15 минут для 200 сцен...")
    confirm = input("Продолжить? (y/n): ").strip().lower()
    
    if confirm != 'y':
        print("⏭️  Пропускаем enrichment")
        return False
    
    os.system("python src/scene_enricher.py")
    return True


def run_context_analysis():
    """Запуск анализа контекста"""
    print("\n" + "="*60)
    print("🎬 ШАГ 2: Context Analysis (Narrative Structure)")
    print("="*60 + "\n")
    
    print("Это займет ~30-60 секунд...")
    
    os.system("python src/gemini_context_analyzer.py")
    return True


def run_director():
    """Запуск context-aware director"""
    print("\n" + "="*60)
    print("🎬 ШАГ 3: Context-Aware Director (Script Analysis)")
    print("="*60 + "\n")
    
    os.system("python src/gemini_director.py")
    return True


def run_matcher():
    """Запуск context-aware matcher"""
    print("\n" + "="*60)
    print("🎬 ШАГ 4: Context-Aware Matcher (Scene Selection)")
    print("="*60 + "\n")
    
    print("Это займет ~5-10 минут в зависимости от количества shots...")
    
    os.system("python src/gemini_matcher.py")
    return True


def check_results():
    """Проверка результатов"""
    print("\n" + "="*60)
    print("✅ PIPELINE ЗАВЕРШЕН")
    print("="*60 + "\n")
    
    from utils import load_config
    cfg = load_config()
    cache_dir = cfg["paths"]["cache_dir"]
    
    print("📄 Созданные файлы:")
    
    files_to_check = [
        ("enriched_scene_index.json", "Обогащенные сцены"),
        ("narrative_context.json", "Контекст повествования"),
        ("gemini_shots_v2.json", "Shots с таймингами"),
        ("gemini_edit_plan_v2.json", "Финальный edit plan")
    ]
    
    for filename, description in files_to_check:
        path = os.path.join(cache_dir, filename)
        if Path(path).exists():
            size = Path(path).stat().st_size / 1024
            print(f"   ✅ {description}: {size:.1f} KB")
        else:
            print(f"   ❌ {description}: НЕ СОЗДАН")
    
    print("\n📝 Следующие шаги:")
    print("   1. Экспорт timeline:")
    print("      python src/gemini_timeline_exporter.py")
    print("\n   2. Экспорт в Premiere Pro:")
    print("      python src/gemini_premiere_xml.py")
    print("\n   3. Или рендер напрямую:")
    print("      python src/renderer.py")


def main():
    """Основной запуск"""
    print("🎬 SculptorPro - Context-Aware Pipeline Runner\n")
    print("Этот скрипт запустит полный обновленный pipeline:")
    print("  1. Scene Enrichment (Gemini Vision)")
    print("  2. Context Analysis (Narrative Structure)")
    print("  3. Context-Aware Director")
    print("  4. Context-Aware Matcher\n")
    
    # Проверка prerequisites
    if not check_prerequisites():
        return
    
    print("\n✅ Все базовые файлы на месте!")
    
    # Выбор режима
    print("\n🎯 Режимы запуска:")
    print("   1. Полный pipeline (все шаги)")
    print("   2. Только enrichment + context")
    print("   3. Только director + matcher (если уже есть enriched данные)")
    print("   4. Отдельные шаги (интерактивно)")
    
    try:
        mode = input("\nВыбери режим (1-4): ").strip()
        
        if mode == "1":
            # Полный pipeline
            run_enrichment()
            run_context_analysis()
            run_director()
            run_matcher()
            check_results()
        
        elif mode == "2":
            # Только подготовка данных
            run_enrichment()
            run_context_analysis()
            print("\n✅ Данные подготовлены! Теперь можно запустить director:")
            print("   python src/gemini_director_v2.py")
        
        elif mode == "3":
            # Только обработка (если данные есть)
            run_director()
            run_matcher()
            check_results()
        
        elif mode == "4":
            # Интерактивный режим
            print("\n📋 Интерактивный режим\n")
            
            if input("1. Запустить enrichment? (y/n): ").strip().lower() == 'y':
                run_enrichment()
            
            if input("2. Запустить context analysis? (y/n): ").strip().lower() == 'y':
                run_context_analysis()
            
            if input("3. Запустить director? (y/n): ").strip().lower() == 'y':
                run_director()
            
            if input("4. Запустить matcher? (y/n): ").strip().lower() == 'y':
                run_matcher()
            
            check_results()
        
        else:
            print("❌ Неверный режим")
    
    except KeyboardInterrupt:
        print("\n\n👋 Pipeline прерван")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()