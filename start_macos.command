#!/bin/bash
# Запуск на macOS двойным щелчком. Если macOS не открывает файл, скачанный из интернета, откройте
# «Системные настройки», раздел «Конфиденциальность и безопасность», и нажмите «Всё равно открыть»
# (macOS 15 и новее). В macOS 14 и раньше достаточно щёлкнуть файл правой кнопкой и выбрать «Открыть».
cd "$(dirname "$0")" || exit 1
for py in python3.12 python3.13 python3.11 python3.14 \
          /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
          /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3; do
  if command -v "$py" >/dev/null 2>&1 && \
     "$py" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)' 2>/dev/null; then
    exec "$py" run.py "$@"
  fi
done
echo "Не найден Python версии от 3.11 до 3.14."
echo "Установите Python 3.12 с сайта python.org и запустите этот файл снова."
open "https://www.python.org/downloads/macos/"
read -r -p "Нажмите Enter, чтобы закрыть окно"
